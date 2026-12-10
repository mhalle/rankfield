const sleep = (ms) => new Promise(r => setTimeout(r, ms));
const v = dbg.view, c = dbg.camera;
const P = PARAMS;
const want = new Set(P.show);
for (const s of v.segments) v.shown[s.slot] = want.has(s.id) ? 1 : 0;
dbg.setShown([], true);
const t = v.transforms; const mid = t.volumeMin.map((a, i) => (a + t.volumeMax[i]) / 2);
c.target = new dbg.BABYLON.Vector3(mid[0] + (P.dx||0), mid[1], mid[2] + (P.dz||0));
c.alpha = P.alpha; c.beta = P.beta; c.radius = P.radius;
const inputs = [...document.querySelectorAll("input,select")];
const byLabel = (txt) => [...document.querySelectorAll("label")].find(l => l.textContent.trim().toLowerCase().startsWith(txt));
if (P.cut) {
  const row = byLabel("cut").parentElement;
  const box = row.querySelector("input[type=checkbox]"), sel = row.querySelector("select");
  sel.value = String(P.cut.axis); sel.dispatchEvent(new Event("change"));
  if (!box.checked) box.click();
  let pos = row.nextElementSibling; while (pos && !(pos.matches && pos.matches("input[type=range]")) && !(pos.querySelector && pos.querySelector("input[type=range]"))) pos = pos.nextElementSibling;
  if (pos && !pos.matches("input")) pos = pos.querySelector("input[type=range]");
  if (P.cut.flip) [...row.querySelectorAll("button")].find(b => /flip/.test(b.textContent))?.click();
  if (pos) { pos.value = String(Number(pos.min||0) + P.cut.pos * (Number(pos.max||1) - Number(pos.min||0))); pos.dispatchEvent(new Event("input")); }
}
if (P.image) {
  const lab = byLabel("image"); const box = lab && (lab.parentElement.querySelector("input[type=checkbox]"));
  if (box && !box.checked) { box.click(); for (let i = 0; i < 60 && !v.image; i++) await sleep(500); }
}
for (const [name, frac] of Object.entries(P.sliders || {})) {
  const lab = [...document.querySelectorAll("label")].find(l => l.textContent.trim().toLowerCase() === name);
  const inp = lab && (lab.querySelector("input[type=range]") || lab.parentElement.querySelector("input[type=range]"));
  if (inp) { inp.value = String(Number(inp.min||0) + frac * (Number(inp.max||1) - Number(inp.min||0))); inp.dispatchEvent(new Event("input")); inp.dispatchEvent(new Event("change")); }
}
for (const [txt, on] of Object.entries(P.checks || {})) {
  const lab = [...document.querySelectorAll("label")].find(l => l.textContent.trim().toLowerCase().startsWith(txt));
  const box = lab && lab.querySelector("input[type=checkbox]");
  if (box && box.checked !== on) { box.click(); await sleep(1500); }
}
if (P.fieldChannel !== undefined) {
  const sel = [...document.querySelectorAll("select")].find(s => s.style.display !== "none" && [...s.options].length > 1 && !/^[xyz]$/.test(s.options[0].text));
  if (sel) { sel.value = String(P.fieldChannel); sel.dispatchEvent(new Event("change")); }
}
for (let i = 0; i < 40 && P.checks && P.checks["field view"] && !v.field; i++) await sleep(500);
if (P.fieldFloor !== undefined && v.fieldMaterial) {
  const dens = P.fieldDensity;
  v.fieldMaterial.setFloat("floorLogits", P.fieldFloor);
  if (dens !== undefined) v.fieldMaterial.setFloat("density", dens);
}
dbg.invalidate(6000);
return { fcut: v.fieldMaterial && JSON.stringify([v.fieldMaterial._vectors3?.cutNormal, v.fieldMaterial._floats?.cutOffset]), cutOn: v.cutOn, field: !!v.fieldMode, opts: [...document.querySelectorAll('select')].map(s=>[...s.options].map(o=>o.value+':'+o.text).join('|')), cutpos: v.cutFraction, mid, image: !!v.image, cut: v.cutOn, labels: [...document.querySelectorAll("label")].map(l => l.textContent.trim()).slice(0, 30) };
