(() => { const v = dbg.view; const want = new Set(WANT);
  for (const s of v.segments) v.shown[s.slot] = want.has(s.id) ? 1 : 0;
  dbg.setShown([], true); v.framed = false; dbg.frameContent(); dbg.invalidate(3000);
  return v.segments.map(s => [s.id, s.slot, v.shown[s.slot]]); })()
