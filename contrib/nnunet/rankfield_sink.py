"""rankfield from nnU-Net's predictor: the whole-volume entry point and the streaming sink.

``encode_nnunet`` encodes the finished logits of one case (the return value of
``nnUNetPredictor.predict_logits_from_preprocessed_data``) and places the field, so that a restore
onto ``"input"`` lands where nnU-Net's export puts its labels. ``RankfieldSink`` does the same from
``nnUNetPredictorStreaming`` without the logit volume ever existing: set as the predictor's
``source_plane_sink`` (``source_plane_sink.patch`` beside this file adds the hook), it is handed
each finished model-grid slice in order and encodes it with :class:`rankfield.Encoder` on the
predictor's device; only the compact planes reach the host. The field is byte for byte what
``encode_nnunet`` gives on the same logits.

Not part of the rankfield package: it needs nnU-Net (and nibabel, which nnU-Net brings).
docs/nnunet.md explains the placement; its measurements were taken with this code.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

import rankfield as rf


def canonical_geometry(props, transpose_forward):
    """Where nnU-Net's array (after the reader and transpose_forward) sits in the world, as a
    rankfield Geometry (LPS millimeters, one direction row per array axis), and the image's
    original orientation code. Properties without the reader's record (an in-memory array, say)
    get the array's own index frame: axes along L, P, S at the case's spacing, origin 0."""
    if "nibabel_stuff" in props:          # NibabelIO(WithReorient): RAS affine, array axes reversed
        import nibabel as nib
        nb = props["nibabel_stuff"]
        a = np.asarray(nb.get("reoriented_affine", nb["original_affine"]), float)
        lps = np.diag([-1.0, -1.0, 1.0])
        rows = [lps @ a[:3, 2], lps @ a[:3, 1], lps @ a[:3, 0]]
        origin = lps @ a[:3, 3]
        code = "".join(nib.aff2axcodes(nb["original_affine"]))
    elif "sitk_stuff" in props:           # SimpleITKIO: LPS, array (z, y, x) from index (x, y, z)
        import nibabel as nib
        st = props["sitk_stuff"]
        d = np.asarray(st["direction"], float).reshape(3, 3)
        sx, sy, sz = st["spacing"]
        rows = [d[:, 2] * sz, d[:, 1] * sy, d[:, 0] * sx]
        origin = np.asarray(st["origin"], float)
        ras = np.eye(4)
        ras[:3, :3] = np.diag([-1.0, -1.0, 1.0]) @ d
        code = "".join(nib.aff2axcodes(ras))
    else:
        sp = [float(s) for s in props["spacing"]]
        rows = [np.eye(3)[i] * sp[i] for i in range(3)]
        origin, code = np.zeros(3), "LPS"
    rows = [rows[i] for i in transpose_forward]
    return rf.Geometry(shape=tuple(int(n) for n in props["shape_before_cropping"]),
                       directions=tuple(tuple(float(v) for v in r) for r in rows),
                       origin=tuple(float(v) for v in origin)), code


def place(code: rf.RankField, plans_manager, configuration_manager, label_manager, props) -> rf.RankField:
    """Attach labels, geometry and frame to a field encoded on nnU-Net's model grid (the
    preprocessed array's axis order), in place; returns it."""
    spacing = tuple(float(props["spacing"][i]) for i in plans_manager.transpose_forward)
    model_spacing = tuple(float(s) for s in configuration_manager.spacing)
    if len(model_spacing) == 2:                                        # 2d configurations
        model_spacing = (spacing[0], *model_spacing)
    model_shape = tuple(int(n) for n in code.support.shape[1:])
    start = [int(lo) for lo, _ in props["bbox_used_for_cropping"]]
    crop = rf.Grid(shape=tuple(int(n) for n in props["shape_after_cropping_and_before_resampling"]),
                   spacing=spacing, origin=tuple(i * s for i, s in zip(start, spacing)))
    canonical, orientation = canonical_geometry(props, plans_manager.transpose_forward)
    frame = rf.Frame(source=rf.Grid(shape=canonical.shape, spacing=spacing),
                     model_source=crop,                  # nnU-Net crops to nonzero, then resamples
                     model_shape=model_shape, model_spacing=model_spacing,
                     convention="center",                # skimage resize / zoom(grid_mode=True)
                     canonical=canonical, original_orientation=orientation)
    if label_manager.has_regions:
        code.labels = [int(c) for c in label_manager.regions_class_order]
    else:
        code.labels = list(range(int(code.meta["classes"])))     # nnU-Net's labels are consecutive
    # the model grid in the world: it spans the crop's outer faces (voxel-center rule)
    step = [c * s / m for c, s, m in zip(crop.shape, spacing, model_shape)]
    first = [(i + 0.5 * c / m - 0.5) * s for i, c, m, s in zip(start, crop.shape, model_shape, spacing)]
    code.geometry = canonical.regrid(model_shape, step, offset=first)
    code.frame = frame.to_meta()
    return code


def encode_nnunet(logits, plans_manager, configuration_manager, label_manager, props, *, depth=6,
                  **encode_kwargs) -> rf.RankField:
    """The finished logits of one case (the return value of predict_logits_from_preprocessed_data)
    -> a RankField whose restore onto "input" lands where nnU-Net's export puts its labels."""
    if label_manager.has_regions:
        code = rf.encode_regions(logits, **encode_kwargs)
    else:
        code = rf.encode(logits, depth=depth, **encode_kwargs)
    return place(code, plans_manager, configuration_manager, label_manager, props)


def _transposed(code: rf.RankField, axes) -> rf.RankField:
    """The field with its three spatial axes reordered (``axes`` as for np.transpose)."""
    if list(axes) == [0, 1, 2]:
        return code

    def t(a, lead):
        if a is None:
            return None
        return np.ascontiguousarray(np.transpose(a, list(range(lead)) + [lead + i for i in axes]))

    meta = dict(code.meta)
    meta["shape"] = [int(code.meta["shape"][i]) for i in axes]
    return rf.RankField(ranks=t(code.ranks, 1), support=t(code.support, 1), tail=t(code.tail, 0),
                        meta=meta, tails=None if code.tails is None else {k: t(v, 0) for k, v in code.tails.items()})


class RankfieldSink:
    """``nnUNetPredictorStreaming.source_plane_sink`` -> one placed RankField per case.

    ``predictor`` supplies the plans, configuration and label managers. Each finished case's
    field goes to ``on_field(field, properties)`` if given (batch prediction: write it there),
    and is kept as ``last`` / ``last_properties`` either way. ``depth``, ``memory_budget`` and
    the other keywords are :class:`rankfield.Encoder`'s (region models take
    :class:`rankfield.RegionEncoder`'s: ``clip``, ``threshold``, ``memory_budget``).

    The predictor hands over slices along its slab axis, which need not be the first; the field
    is encoded in that order and transposed back to the model grid's at the end (a copy of the
    compact planes only).
    """

    def __init__(self, predictor, *, depth: int = 6, memory_budget: int | None = None,
                 on_field: Callable | None = None, **encode_kwargs):
        self.predictor = predictor
        self.depth, self.memory_budget, self.encode_kwargs = depth, memory_budget, encode_kwargs
        self.on_field = on_field
        self.last = self.last_properties = None
        self._enc = None

    def begin(self, slab_axis: int, source_shape, properties):
        a = int(slab_axis)
        self._order = [a] + [ax for ax in range(3) if ax != a]
        self._properties = properties
        self._next = 0
        planes = int(source_shape[a])
        if self.predictor.label_manager.has_regions:
            self._enc = rf.RegionEncoder(memory_budget=self.memory_budget, planes=planes, **self.encode_kwargs)
        else:
            self._enc = rf.Encoder(depth=self.depth, memory_budget=self.memory_budget, planes=planes,
                                   **self.encode_kwargs)

    def put(self, i: int, logits):
        if i != self._next:
            raise ValueError(f"source slice {i} arrived out of order (expected {self._next})")
        self._enc.put(logits)
        self._next += 1

    def finish(self):
        enc, self._enc = self._enc, None
        code = _transposed(enc.close(), np.argsort(self._order))
        p = self.predictor
        place(code, p.plans_manager, p.configuration_manager, p.label_manager, self._properties)
        self.last, self.last_properties = code, self._properties
        if self.on_field is not None:
            self.on_field(code, self._properties)

    def abort(self):
        self._enc = None
