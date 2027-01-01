"""Floor-plane visual odometry (playground/floor_odometry.py) on the walking robot in the playground."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "playground"))
pytest.importorskip("mujoco")
pytest.importorskip("cv2")

from policies import PolicyRegistry  # noqa: E402

POLICIES = ROOT / "playground" / "policies_v15.json"
if not PolicyRegistry(POLICIES).specs:
    pytest.skip("the trained models are not here", allow_module_level=True)


def test_camera_height_and_orientation_come_from_the_joints_and_imu():
    from floor_odometry import FloorOdometry
    from eval_floor_odometry import robot_joints
    from sim import SimCore

    sim = SimCore(PolicyRegistry(POLICIES), seed=0, firm_floor=True)
    try:
        sim.look(30, 15, seconds=1e6)    # a turned, nodding head must be in the kinematics
        for _ in range(100):
            with sim.lock:
                sim.step()
        m, d = sim.model, sim.data
        q0, nq = robot_joints(sim)
        adr = m.sensor_adr[m.sensor("orientation").id]
        r_cam, cam_rel, h = FloorOdometry(m, 320, 240).camera_pose(d.qpos[q0:q0 + nq], d.sensordata[adr:adr + 4])
        cid = m.camera("eye").id
        assert abs(h - d.cam_xpos[cid][2]) < 0.003                       # floor at z = 0
        assert np.allclose(cam_rel, d.cam_xpos[cid] - d.xpos[sim.trunk], atol=1e-3)
        assert np.allclose(r_cam, d.cam_xmat[cid].reshape(3, 3), atol=1e-3)
    finally:
        sim.close()


def test_walking_straight_it_tracks_better_than_dead_reckoning():
    from eval_floor_odometry import run_route

    res, rows = run_route("short", [(6.0, 0.2, 0.0, 0.0, None)], "textured", 20, 320, 240, 0.0, 0, None)
    assert res["lost_frames"] == 0
    assert res["camera_height_err_mm"] < 3
    assert res["path_m"] > 1.0
    assert res["vo"]["max_m"] < 0.03
    assert res["vo"]["final_m"] < res["dr"]["final_m"]
    assert not any(math.isnan(v) for r in rows for v in r["vo"])


def test_a_sideways_shove_shows_up_in_the_odometry_but_not_in_dead_reckoning():
    from eval_floor_odometry import run_route

    res, rows = run_route("shove", [(2.0, 0.0, 0.0, 0.0, None), ("push", 0.0, 4.0, 0.2), (3.0, 0.0, 0.0, 0.0, None)],
                          "textured", 20, 320, 240, 0.0, 0, None)
    moved = np.linalg.norm(np.array(rows[-1]["gt"]) - np.array(rows[0]["gt"]))
    assert moved > 0.015                         # the shove made it step
    assert res["dr"]["final_m"] > 0.8 * moved    # standing still by command: dead reckoning stays put
    assert res["vo"]["final_m"] < 0.3 * moved
