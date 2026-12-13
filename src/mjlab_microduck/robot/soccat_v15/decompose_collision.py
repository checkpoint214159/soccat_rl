"""Convex decomposition (CoACD) of the concave SoCCat meshes for collision.

MuJoCo collides a mesh geom as its convex hull. For open shells (BACK, FRONT, HEADSHELL, ARM*, HAUNCH,
FOOT) and the strongly concave brackets that hull fills space the part does not occupy (the back shell's
hull swallows the hips), so those meshes get convex pieces instead:
hardware/stl/collision/<mesh>_<i>.stl. build_mjcf.py uses the pieces when they exist, else the hull.

    uv run --no-project --python 3.12 --with coacd --with trimesh python decompose_collision.py [MESH ...]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")      # keep it light on a laptop
import coacd  # noqa: E402
import trimesh  # noqa: E402

_HERE = Path(__file__).resolve().parent
STL = _HERE / "assets" if (_HERE / "assets").is_dir() else _HERE.parent / "hardware" / "stl"   # repo / package layout
OUT = STL / "collision"
# hull/volume > ~1.5 or not watertight (measured on the v1.5 export)
CONCAVE = ["BACK", "FRONT", "HEADSHELL", "ARML", "ARMR", "leg_L_HAUNCH", "leg_R_HAUNCH", "leg_L_FOOT", "leg_R_FOOT",
           "LIPL", "LIPR", "APOCKL", "APOCKR", "SCRL", "SCRR", "SHBRL", "SHBRR", "leg_L_YB", "leg_R_YB", "HPOSTL", "HPOSTR"]
THRESHOLD = 0.03   # CoACD concavity threshold (smaller = more, tighter pieces)
MAX_HULLS = 24
# Finer settings where parts sit ~1 mm apart (head shell over the back shell's neck rim).
FINE = {"HEADSHELL": (0.01, 64), "BACK": (0.01, 64)}


def decompose(name: str) -> int:
    t = trimesh.load(STL / f"{name}.stl", force="mesh")
    t0 = time.time()
    thr, nmax = FINE.get(name, (THRESHOLD, MAX_HULLS))
    parts = coacd.run_coacd(coacd.Mesh(t.vertices, t.faces), threshold=thr, max_convex_hull=nmax,
                            preprocess_mode="auto", seed=0)
    for old in OUT.glob(f"{name}_*.stl"):
        old.unlink()
    for i, (v, f) in enumerate(parts):
        trimesh.Trimesh(v, f).export(OUT / f"{name}_{i}.stl")
    print(f"{name}: {len(parts)} pieces in {time.time() - t0:.1f} s", flush=True)
    return len(parts)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    coacd.set_log_level("error")
    for n in sys.argv[1:] or CONCAVE:
        decompose(n)
