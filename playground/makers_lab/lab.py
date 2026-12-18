"""Makers Lab soldering tables as MuJoCo shapes, built from individual trapezoid tables.

One table = a trapezoid, 152 cm on the long edge, 80 cm on the short edge, 69 cm deep, so each end
is cut 36 cm on a diagonal. Tables alternate (long edge on the centre line, then short, then long)
so they tile into a straight strip. A cluster = two strips meeting at a centre split line, the ends
pointed on the centre line. A 2 m white cable bar sits on the right strip next to the split, with
blue soldering stations on both sides of it. Walls, pillars, chairs and cabinets are left out.

Frame: x along the cluster, y across, z up, metres. Origin = the cluster's centre on the floor.
MEASURED: table 1.52 / 0.80 / 0.69, 0.75 tall, bar 2.0 x 0.10, station 0.10 x 0.06.
ESTIMATE: heights, legs, the bar's exact place; marked below.

  uv run python playground/makers_lab/lab.py          # writes makers_lab_tables.xml + renders/*.png
  from makers_lab.lab import add_lab; add_lab(spec)   # inside playground/sim.py edit()
"""

from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent

# ---- measured ---------------------------------------------------------------------------------
LONG, SHORT, DEPTH = 1.52, 0.80, 0.69      # one trapezoid table (m)
BAR = (2.0, 0.10, 0.08)                    # white cable bar: length, width, height (height ESTIMATE)
STATION = (0.10, 0.06, 0.15)               # blue station: along, across, height (height ESTIMATE)
# ---- the cluster --------------------------------------------------------------------------------
TABLES_PER_SIDE = 5        # 5 x 2 = 10 tables
CLUSTER = (0.0, 0.0)       # centre of the cluster on the floor (x, y)
# ---- estimates --------------------------------------------------------------------------------
TABLE_H = 0.75             # top height (m), MEASURED
TOP_T = 0.04               # top thickness (m)
LEG = 0.02                 # leg half-thickness (m): 4 cm square
LEG_INSET = 0.07           # leg centre from the table's corner, towards its middle (m)
SEAM = 0.006               # visual gap between neighbouring tables (m)
STATIONS_PER_SIDE = 4
# ---- tabletop surface (MEASURED) ----------------------------------------------------------------
STEP_RANGE = (0.001, 0.003)   # height step between neighbouring tables: 1-3 mm, drawn per table
STEP_SEED = 0                 # change for a different draw (training would redraw every episode)
CUP_D, CUP_H = 0.09, 0.002    # black round cable-hole cups: 9 cm across, 2 mm proud of the top
CUP_FROM_SHORT = 0.08         # gap from the table's short edge to the cup's edge
CUP_GAP = 0.55                # gap between a table's two cups (edge to edge), centred on the table
BAR_GAP = 0.02             # bar's edge to the centre split, on the right strip (m)
ROBOT_START = (0.0, -1.6)  # open floor beside the cluster

CUT = (LONG - SHORT) / 2
WOOD_ALT = (0.82, 0.55, 0.3, 1)
WOOD, BLACK, CONCRETE = (0.62, 0.38, 0.2, 1), (0.08, 0.08, 0.08, 1), (0.66, 0.64, 0.6, 1)
WHITE, BLUE, SPLIT = (0.93, 0.93, 0.9, 1), (0.15, 0.25, 0.75, 1), (0.1, 0.1, 0.1, 1)
BOX, MESH = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH


def _tables(xc, yc):
    """Yield (name, 4 floor-plan corners) for every table: centre-edge pair first, then outer pair."""
    widths = [LONG if i % 2 == 0 else SHORT for i in range(TABLES_PER_SIDE)]
    a = xc - sum(widths) / 2                           # left end of the centre line
    for i, w in enumerate(widths):
        long_on_centre = i % 2 == 0
        for side, sgn in (("l", 1), ("r", -1)):
            yi, yo = yc + sgn * SEAM, yc + sgn * DEPTH
            if long_on_centre:
                pts = [(a, yi), (a + w, yi), (a + w - CUT, yo), (a + CUT, yo)]
            else:
                pts = [(a, yi), (a + w, yi), (a + w + CUT, yo), (a - CUT, yo)]
            # shrink a hair towards the middle so each table reads as its own piece
            mx, my = np.mean(pts, axis=0)
            pts = [(x + (mx - x) * 0.004, y + (my - y) * 0.012) for x, y in pts]
            yield f"t{i}{side}", pts, (a + w / 2, yc, sgn, long_on_centre)
        a += w


def _items():
    """('box'|'paint', name, centre, half-size, rgba) or ('prism', name, vertices, rgba). paint = no collision."""
    it = []
    xc, yc = CLUSTER
    h = (TABLE_H - TOP_T) / 2
    rng = np.random.default_rng(STEP_SEED)
    for name, pts, (tx, yc_, sgn, long_on_centre) in _tables(xc, yc):
        raised = (int(name[1]) + (name[2] == "r")) % 2 == 1     # checkerboard: every join has one raised side
        dz = rng.uniform(*STEP_RANGE) if raised else 0.0
        top = TABLE_H + dz
        verts = [c for x, y in pts for z in (top - TOP_T, top) for c in (x, y, z)]
        it.append(("prism", f"{name}_top", verts, WOOD_ALT if raised else WOOD))
        # two cups, near the short edge (the outer edge when the long edge is on the centre line)
        r = CUP_D / 2
        cy = yc_ + sgn * ((DEPTH - CUP_FROM_SHORT - r) if long_on_centre else (CUP_FROM_SHORT + r))
        for k, off in enumerate((-(CUP_GAP / 2 + r), CUP_GAP / 2 + r)):
            it.append(("cyl", f"{name}_cup{k}", (tx + off, cy, top + CUP_H / 2), (r, CUP_H / 2, 0), BLACK))
        mx, my = np.mean(pts, axis=0)
        for k, (x, y) in enumerate(pts):
            d = np.hypot(mx - x, my - y)
            lx, ly = x + (mx - x) * LEG_INSET / d, y + (my - y) * LEG_INSET / d
            it.append(("box", f"{name}_leg{k}", (lx, ly, h), (LEG, LEG, h), BLACK))
    centre_len = sum(LONG if i % 2 == 0 else SHORT for i in range(TABLES_PER_SIDE))
    it.append(("paint", "split", (xc, yc, TABLE_H + 0.0005), (centre_len / 2, 0.006, 0.0005), SPLIT))
    by = yc - (BAR_GAP + BAR[1] / 2)
    it.append(("box", "bar", (xc, by, TABLE_H + BAR[2] / 2), tuple(v / 2 for v in BAR), WHITE))
    for side, sgn in (("l", 1), ("r", -1)):
        for k in range(STATIONS_PER_SIDE):
            sx = xc - BAR[0] / 2 + (k + 0.5) * BAR[0] / STATIONS_PER_SIDE
            sy = by + sgn * (BAR[1] / 2 + 0.04 + STATION[1] / 2)
            it.append(("box", f"station_{side}{k}", (sx, sy, TABLE_H + STATION[2] / 2),
                       tuple(v / 2 for v in STATION), BLUE))
    return it


def add_lab(spec, with_floor=False):
    """Add the cluster to an MjSpec. Solids collide like the playground props (bits 15)."""
    wb = spec.worldbody
    if with_floor:
        wb.add_geom(name="lab_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                    rgba=CONCRETE, contype=1, conaffinity=15)
    for item in _items():
        if item[0] == "cyl":
            _, name, c, hs, rgba = item
            wb.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=list(c), size=list(hs),
                        rgba=list(rgba), contype=15, conaffinity=15)
        elif item[0] in ("box", "paint"):
            kind, name, c, hs, rgba = item
            bits = 15 if kind == "box" else 0
            wb.add_geom(name=name, type=BOX, pos=list(c), size=list(hs), rgba=list(rgba), contype=bits, conaffinity=bits)
        else:
            _, name, verts, rgba = item
            spec.add_mesh(name=f"{name}_mesh", uservert=verts)
            wb.add_geom(name=name, type=MESH, meshname=f"{name}_mesh", rgba=list(rgba), contype=15, conaffinity=15)


def _look(spec, name, pos, target, fovy=60):
    f = np.subtract(target, pos); f = f / np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1]); r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    spec.worldbody.add_camera(name=name, pos=list(pos), xyaxes=[*r, *u], fovy=fovy)


def build():
    spec = mujoco.MjSpec()
    spec.modelname = "makers_lab_tables"
    spec.visual.headlight.ambient = [0.5, 0.5, 0.5]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    wb = spec.worldbody
    wb.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.5, 0.5, 0.5])
    add_lab(spec, with_floor=True)
    rx, ry = ROBOT_START
    wb.add_geom(name="soccat_size_marker", type=BOX, pos=[rx, ry, 0.125], size=[0.06, 0.04, 0.125],
                rgba=[1, 0.2, 0.6, 1], contype=0, conaffinity=0)
    wb.add_camera(name="plan", pos=[0, 0, 7], xyaxes=[1, 0, 0, 0, 1, 0], fovy=45)
    _look(spec, "side", (4.5, -4.0, 2.0), (0.0, 0.0, 0.4))
    _look(spec, "row_end", (-5.2, 0.0, 2.6), (0.3, 0.0, 0.3), fovy=50)           # like the photo down a row
    _look(spec, "robot_eye", (rx, ry, 0.25), (0.0, 0.0, 0.2), fovy=70)
    return spec


if __name__ == "__main__":
    spec = build()
    model = spec.compile()
    (HERE / "makers_lab_tables.xml").write_text(spec.to_xml())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    out = HERE / "renders"; out.mkdir(exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    from PIL import Image
    with mujoco.Renderer(model, 720, 960) as r:
        for cam in ("plan", "side", "row_end", "robot_eye"):
            r.update_scene(data, camera=cam)
            Image.fromarray(r.render()).save(out / f"{cam}.png")
    print(f"{model.ngeom} geoms -> {HERE / "makers_lab_tables.xml"}, renders in {out}")
