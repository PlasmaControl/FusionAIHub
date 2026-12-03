"""CERAUTO tangential ROT vs ROTC near 3.0 s, per channel, with R and Z."""
import sys

import MDSplus
import numpy as np

c = MDSplus.Connection("atlas.gat.com")
for shot in [int(s) for s in sys.argv[1:]]:
    c.openTree("IONS", shot)
    print(shot)
    for ch in range(1, 49):
        b = rf"\IONS::TOP.CER.CERAUTO.TANGENTIAL.CHANNEL{ch:02d}"
        try:
            t = np.asarray(c.get(f"dim_of({b}:ROT)").data())
            rot = np.asarray(c.get(f"{b}:ROT").data())
        except Exception:
            continue
        try:
            rotc = np.asarray(c.get(f"{b}:ROTC").data())
        except Exception:
            rotc = np.full_like(rot, np.nan)
        r = np.ravel(c.get(f"{b}:R").data())[0]
        w = (t >= 3000) & (t < 3050)
        if not w.any():
            continue
        print(f"  T{ch:02d} R={r:.3f}  ROT={rot[w].mean():8.1f}  ROTC={rotc[w].mean():8.1f} km/s")
