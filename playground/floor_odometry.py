"""Floor-plane visual odometry: where the robot is, from the eye camera, the IMU orientation and the joint angles.

Uses only what the real robot has: a camera image, the IMU board's orientation (no acceleration), the servo angles and
the robot model. No depth, no ground truth.

Each frame:
  1. Kinematics. The joint angles and the IMU orientation put the robot model in a frame that is level and shares the
     robot's heading (the trunk at the origin). That gives the camera's orientation, its offset from the trunk and, from
     the lower foot sole, its height above the floor. Head turns and nods are in the joint angles, so they need no
     special handling.
  2. Tracking. Corners on the floor part of the image are tracked from the last frame (pyramidal Lucas-Kanade with a
     forward-backward check).
  3. Floor points. Each tracked corner's ray is cut with the floor plane, once from the last camera pose and once from
     this one. A point fixed on the floor gives   c_now - c_last = p_last - p_now   (c: the camera over the floor).
  4. Robust fit. Rotation is known from the IMU, so only the 2D translation is fitted: the median, then the mean of the
     points that agree with it. Props, legs and walls do not lie on the floor and are rejected.

Known limits: a flat floor with some texture; slow drift like any odometry (no map, no loop closure); the IMU heading
also drifts on the robot (game rotation vector), which turns into position drift.
"""

from __future__ import annotations

import math

import cv2
import mujoco
import numpy as np

FLOOR_MAX_RANGE_M = 1.5       # ignore floor points further than this (few pixels per cm out there)
MIN_DOWN_ANGLE = math.radians(6.0)   # rays flatter than this hardly hit the floor
INLIER_M = 0.012              # a floor point agreeing with the fit to within this
MIN_INLIERS = 8
MAX_FEATURES, MIN_FEATURES = 150, 60
FB_MAX_PX = 1.0               # forward-backward tracking error allowed


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


class FloorOdometry:
    def __init__(self, model: mujoco.MjModel, width: int, height: int, camera="eye", trunk="trunk_base",
                 imu_site="imu", foot_sites=("left_foot", "right_foot")):
        self.model, self.W, self.H = model, int(width), int(height)
        self.data = mujoco.MjData(model)
        self.cam = model.camera(camera).id
        self.trunk = model.body(trunk).id
        self.imu = model.site(imu_site).id
        self.feet = [model.site(s).id for s in foot_sites]
        self.f = (self.H / 2) / math.tan(math.radians(float(model.cam_fovy[self.cam])) / 2)
        jnt = model.body_jntadr[self.trunk]
        if jnt < 0 or model.jnt_type[jnt] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("the trunk needs a free joint")
        self.free_q = model.jnt_qposadr[jnt]
        self.reset()

    def reset(self, x=0.0, y=0.0):
        self.c = None                 # camera position over the floor (xy), world frame
        self.start = np.array([x, y], float)
        self.prev = None              # (gray, points Nx2, camera rotation, camera height)
        self.status, self.inliers, self.tracked = "starting", 0, 0

    # -- kinematics ----------------------------------------------------------------------------------------------------
    def camera_pose(self, qpos_joints: np.ndarray, imu_quat) -> tuple[np.ndarray, np.ndarray, float]:
        """-> camera rotation (world frame), camera position relative to the trunk origin, camera height over the floor.

        qpos_joints: the model's qpos after the free joint (joint angles as the encoders read them).
        imu_quat: the IMU site's orientation in the world (w, x, y, z), as the IMU board reports it.
        """
        d, m = self.data, self.model
        d.qpos[:] = m.qpos0
        d.qpos[self.free_q + 7:self.free_q + 7 + len(qpos_joints)] = qpos_joints
        d.qpos[self.free_q:self.free_q + 3] = 0.0
        d.qpos[self.free_q + 3:self.free_q + 7] = [1, 0, 0, 0]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)   # camera poses are not part of mj_kinematics
        # the IMU site's rotation in the trunk, then the trunk's rotation from what the IMU reports
        r_imu_trunk = d.site_xmat[self.imu].reshape(3, 3)          # trunk at identity: this is site-in-trunk
        r_trunk = quat_to_mat(imu_quat) @ r_imu_trunk.T
        cam_rel = r_trunk @ d.cam_xpos[self.cam]                    # trunk origin at 0
        r_cam = r_trunk @ d.cam_xmat[self.cam].reshape(3, 3)
        floor_z = min((r_trunk @ d.site_xpos[s])[2] for s in self.feet)   # the stance foot is the lower one
        return r_cam, cam_rel, float(cam_rel[2] - floor_z)

    def _floor_points(self, pts: np.ndarray, r_cam: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
        """Pixels -> floor points relative to the camera (xy), and a mask of rays that hit the floor close enough."""
        u, v = pts[:, 0], pts[:, 1]
        rays = np.stack([(u + 0.5 - self.W / 2) / self.f, -(v + 0.5 - self.H / 2) / self.f, -np.ones_like(u)], 1)
        rays = rays @ r_cam.T
        rays = rays / np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
        down = -rays[:, 2]
        ok = down > math.sin(MIN_DOWN_ANGLE)
        s = np.where(ok, h / np.maximum(down, 1e-6), 0.0)
        p = rays[:, :2] * s[:, None]
        ok &= np.linalg.norm(p, axis=1) < FLOOR_MAX_RANGE_M
        return p, ok

    def _floor_mask(self, r_cam: np.ndarray, h: float) -> np.ndarray:
        """Image mask of the pixels whose rays hit the floor within range (where to look for corners)."""
        vs, us = np.mgrid[0:self.H:4, 0:self.W:4]
        _, ok = self._floor_points(np.stack([us.ravel(), vs.ravel()], 1).astype(float), r_cam, h)
        small = ok.reshape(vs.shape).astype(np.uint8) * 255
        return cv2.resize(small, (self.W, self.H), interpolation=cv2.INTER_NEAREST)

    # -- one frame -----------------------------------------------------------------------------------------------------
    def update(self, gray: np.ndarray, qpos_joints: np.ndarray, imu_quat) -> dict:
        r_cam, cam_rel, h = self.camera_pose(qpos_joints, imu_quat)
        if self.c is None:   # the camera starts over the trunk's start position plus its own offset
            self.c = self.start + cam_rel[:2]
        self.status = "tracking"
        if self.prev is not None and len(self.prev[1]):
            g0, p0, r0, h0 = self.prev
            p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, gray, p0.astype(np.float32), None, winSize=(21, 21), maxLevel=3)
            pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray, g0, p1, None, winSize=(21, 21), maxLevel=3)
            good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(pb - p0, axis=1) < FB_MAX_PX)
            p0, p1 = p0[good], p1[good].astype(float)
            f0, ok0 = self._floor_points(p0, r0, h0)
            f1, ok1 = self._floor_points(p1, r_cam, h)
            ok = ok0 & ok1
            deltas = f0[ok] - f1[ok]
            self.tracked = int(len(deltas))
            if len(deltas) >= MIN_INLIERS:
                med = np.median(deltas, axis=0)
                inl = np.linalg.norm(deltas - med, axis=1) < INLIER_M
                self.inliers = int(inl.sum())
                if self.inliers >= MIN_INLIERS:
                    self.c = self.c + deltas[inl].mean(axis=0)
                else:
                    self.status = "lost"
            else:
                self.inliers, self.status = 0, "lost"
            keep = p1[ok]
        else:
            keep = np.zeros((0, 2))
        if len(keep) < MIN_FEATURES:   # top up with new corners on the floor part of the image
            mask = self._floor_mask(r_cam, h)
            for q in keep:
                cv2.circle(mask, (int(q[0]), int(q[1])), 8, 0, -1)
            new = cv2.goodFeaturesToTrack(gray, MAX_FEATURES - len(keep), 0.01, 8, mask=mask)
            if new is not None:
                keep = np.vstack([keep, new.reshape(-1, 2)])
        self.prev = (gray, keep, r_cam, h)
        trunk = self.c - cam_rel[:2]
        return {"x": float(trunk[0]), "y": float(trunk[1]), "status": self.status, "inliers": self.inliers,
                "tracked": self.tracked, "camera_height_m": h}
