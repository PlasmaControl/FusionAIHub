"""Fetch raw TS/CER chords, EFIT equilibria (+ g-files) and ZIPFIT for a few shots.

Direct MDSplus reads (no time averaging), node paths as in
~/data-fetching/new_database_maker.py and IGNITE's modalities.yaml:
TS.BLESSED.<area>:TEMP/DENSITY/R/Z, CER.CERAUTO.TANGENTIAL.CHANNELnn:TEMP/ROT/R/Z,
<EFIT tree>::TOP.RESULTS.GEQDSK:*, ZIPFIT01::TOP.PROFILES.*.

    python fetch_check.py 204011 200729 ...  -> out/<shot>.npz, out/g<shot>.<ms>_<tree>
"""
import sys
from pathlib import Path

import MDSplus
import numpy as np

OUT = Path(__file__).resolve().parent / "out"
EFIT_TREES = ["EFITRT1", "EFIT01", "EFIT02"]
HEADER = ("XDIM", "ZDIM", "RZERO", "RGRID1", "ZMID", "RMAXIS", "ZMAXIS",
          "SSIMAG", "SSIBRY", "BCENTR", "CPASMA")
PROFILES = ("FPOL", "PRES", "FFPRIM", "PPRIME")
GNODES = HEADER + PROFILES + ("PSIRZ", "QPSI", "NBBBS", "RBBBS", "ZBBBS", "LIM",
                              "GTIME", "R", "Z", "RHOVN", "PSIN")
ZIPFIT = ("ETEMPFIT", "EDENSFIT", "ITEMPFIT", "TROTFIT")
T_GFILE_MS = 3000.0

conn = MDSplus.Connection("atlas.gat.com")


def get(expr):
    try:
        return np.asarray(conn.get(expr).data())
    except Exception:
        return None


def _block(values):
    values = np.ravel(values)
    return "".join("".join(f"{v:16.9E}" for v in values[i:i + 5]) + "\n"
                   for i in range(0, len(values), 5))


def write_gfile(g, k, path, shot, tree):
    psi = np.asarray(g["PSIRZ"][k])
    nh, nw = psi.shape
    ms = int(round(float(g["GTIME"][k])))
    h = [float(np.ravel(g[n])[k]) if np.size(g[n]) > 1 else float(g[n]) for n in HEADER]
    rdim, zdim, rcentr, rleft, zmid, rmaxis, zmaxis, simag, sibry, bcentr, cur = h
    text = f"  {tree} {shot} {ms}ms".ljust(48) + f"{0:4d}{nw:4d}{nh:4d}\n"
    text += _block([rdim, zdim, rcentr, rleft, zmid])
    text += _block([rmaxis, zmaxis, simag, sibry, bcentr])
    text += _block([cur, simag, 0.0, rmaxis, 0.0])
    text += _block([zmaxis, 0.0, sibry, 0.0, 0.0])
    for n in PROFILES:
        text += _block(g[n][k])
    text += _block(psi)
    text += _block(g["QPSI"][k])
    nb = int(np.ravel(g["NBBBS"])[k])
    lim = np.asarray(g["LIM"]).reshape(-1, 2)
    text += f"{nb:5d}{len(lim):5d}\n"
    text += _block(np.column_stack([g["RBBBS"][k][:nb], g["ZBBBS"][k][:nb]]))
    text += _block(lim)
    path.write_text(text)


def fetch(shot):
    out = {"shot": shot}
    conn.openTree("ELECTRONS", shot)
    for area in ("CORE", "TANGENTIAL"):
        base = rf"\ELECTRONS::TOP.TS.BLESSED.{area}"
        for q in ("TEMP", "DENSITY", "R", "Z"):
            v = get(f"{base}:{q}")
            if v is not None:
                out[f"ts_{area.lower()}_{q.lower()}"] = v
        t = get(f"dim_of({base}:TEMP,0)")
        if t is not None:
            out[f"ts_{area.lower()}_time"] = t
    conn.openTree("IONS", shot)
    for ch in range(1, 49):
        base = rf"\IONS::TOP.CER.CERAUTO.TANGENTIAL.CHANNEL{ch:02d}"
        for q in ("TEMP", "ROT", "ROTC", "R", "Z"):
            v = get(f"{base}:{q}")
            if v is not None:
                out[f"cer_t{ch:02d}_{q.lower()}"] = v
        t = get(f"dim_of({base}:TEMP)")
        if t is not None:
            out[f"cer_t{ch:02d}_time"] = t
    for tree in EFIT_TREES:
        try:
            conn.openTree(tree, shot)
        except Exception:
            print(shot, tree, "missing", flush=True)
            continue
        g = {n: get(rf"\{tree}::TOP.RESULTS.GEQDSK:{n}") for n in GNODES}
        g = {n: v for n, v in g.items() if v is not None}
        for n, v in g.items():
            out[f"{tree}__{n}"] = v
        need = HEADER + PROFILES + ("PSIRZ", "QPSI", "NBBBS", "RBBBS", "ZBBBS", "LIM", "GTIME")
        if all(n in g for n in need):
            k = int(np.argmin(np.abs(g["GTIME"] - T_GFILE_MS)))
            ms = int(round(float(g["GTIME"][k])))
            write_gfile(g, k, OUT / f"g{shot:06d}.{ms:05d}_{tree}", shot, tree)
        else:
            print(shot, tree, "g-file skipped, missing", [n for n in need if n not in g])
        print(shot, tree, {n: np.shape(g[n]) for n in ("PSIRZ", "GTIME", "R", "Z") if n in g},
              flush=True)
    conn.openTree("ZIPFIT01", shot)
    for sig in ZIPFIT:
        base = rf"\ZIPFIT01::TOP.PROFILES.{sig}"
        for key, expr in (("", base), ("_rhon", f"dim_of({base},0)"),
                          ("_time", f"dim_of({base},1)")):
            v = get(expr)
            if v is not None:
                out[f"zipfit_{sig.lower()}{key}"] = v
    np.savez_compressed(OUT / f"{shot}.npz", **out)
    print(shot, "ts", {k: np.shape(v) for k, v in out.items() if k.startswith("ts_core")},
          "cer chans", sum(k.endswith("_temp") and k.startswith("cer_") for k in out),
          "zipfit", {k: np.shape(v) for k, v in out.items() if k.startswith("zipfit_etemp")},
          flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for s in sys.argv[1:]:
        fetch(int(s))
