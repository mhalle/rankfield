(() => { const v = dbg.view; const want = new Set(WANT);
  for (const s of v.segments) v.shown[s.slot] = want.has(s.id) ? 1 : 0;
  dbg.setShown([], true); v.framed = true; dbg.frameContent();
  const c = dbg.camera; c.radius *= RAD; c.alpha += ALPHA; c.beta = BETA; dbg.invalidate(5000);
  return {r: c.radius, a: c.alpha, b: c.beta, t: [c.target.x, c.target.y, c.target.z], tr: v.transforms && {shape: v.transforms.shapeZYX}}; })()
