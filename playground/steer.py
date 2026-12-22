"""Steering the walker at run time by reweighting its commands (PROTOTYPE).

The walking model is left alone: what gets steered is the (vx, vy, wz) it is given. p is a cloud of short command sequences
around what a simple path follower would ask for; J scores where each would take the robot; the command given is the mean of
    q(u) ~ p(u) exp(-J(u) / LAMBDA),   the minimiser of  E_q[J] + LAMBDA KL(q || p)
(MPPI with samples from p itself). J ends in V, the way still to go from where a sequence ends, so exp(-V / LAMBDA) plays the
part of Doob's h: with V = length of the planned way it knows about detours far beyond the 2.5 s it looks ahead, with
V = straight-line distance it does not.

Sequences that come too near an edge of the table are thrown out, not weighed: no gain in distance buys a fall."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from navigate import CELL, KEEP_OFF

SAMPLES, STEPS, DT = 300, 10, 0.25
SPREAD = np.array([0.05, 0.03, 0.40])           # standard deviation of p around the follower's command
LAMBDA = 0.03                                   # m of way: how sharply better sequences are preferred
HIT, NEAR = 5.0, 0.25                          # cost of touching something, and per second right beside it (m of way)
FACE = 0.15                                     # m of way that facing backwards at the end is worth
# what the walker makes of a command (measured in the playground, v1.5 main model): shares of the asked speeds, slower while
# turning, and a first-order lag. It has no gait below SLOWEST: what is asked for is either nothing or at least that
GAIN, TURN_SLOWS, SLOWEST, LAG_S = np.array([0.95, 0.5, 0.95]), 0.45, 0.11, 0.3      # servos at 7.4 V
GAIN_5V = np.array([0.72, 0.3, 0.77])                                               # at 5 V; sidesteps alone do not work at all


def gain_at(vin):
    """The shares at a servo supply of vin volts, in between or beyond the two that were measured."""
    return GAIN_5V + (GAIN - GAIN_5V) * (np.clip(vin, 4.5, 8.4) - 5.0) / 2.4


def walkable(u):
    """Commands with speeds the walker has: none, or at least SLOWEST."""
    v = np.hypot(u[..., 0], u[..., 1])[..., None]
    k = np.where(v < 0.5 * SLOWEST, 0.0, np.maximum(1.0, SLOWEST / np.maximum(v, 1e-6)))
    return np.concatenate([u[..., :2] * k, u[..., 2:]], -1)


def predict(pose, vel, u, gain=GAIN):
    """pose (x, y, yaw), present velocity in the robot's frame, commands (samples, steps, 3) -> poses (samples, steps, 3)."""
    v = np.repeat(np.asarray(vel, float)[None], len(u), 0)
    p = np.repeat(np.asarray(pose, float)[None], len(u), 0)
    out, a = np.empty(u.shape), 1 - math.exp(-DT / LAG_S)
    for k in range(u.shape[1]):
        want = u[:, k] * gain
        want[:, 0] *= 1 - TURN_SLOWS * np.abs(u[:, k, 2])
        v = v + a * (want - v)
        yaw = p[:, 2] + 0.5 * DT * v[:, 2]
        c, s = np.cos(yaw), np.sin(yaw)
        p = p + DT * np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], -1)
        out[:, k] = p
    return out


def filled(cost):
    """A distance map without holes: cells it cannot get to count as the nearest one it can, and 3 m per m away from it."""
    bad = ~np.isfinite(cost)
    if not bad.any():
        return cost
    d, i = ndimage.distance_transform_edt(bad, return_indices=True)
    return cost[tuple(i)] + 3 * d * CELL


class Steerer:
    def __init__(self, seed=0, gain=GAIN):
        self.gain, self.rng = gain, np.random.default_rng(seed)

    def command(self, pose, vel, follow, limits, field, togo, edge=None):
        """follow: the path follower's command, the middle of p. field: navigate.Field (clearances); togo: V on its cells;
        edge: distance to the table's edge on its cells. -> command, or None when every sequence was thrown out."""
        lo, hi = np.array([limits[k] for k in ("vx", "vy", "wz")]).T
        ends = self.rng.standard_normal((SAMPLES, 2, 3)) * SPREAD       # changes evenly from one to the other
        ends[SAMPLES // 5 * 4:, :, 2] *= 2.0
        t = np.linspace(0, 1, STEPS)[None, :, None]
        u = np.clip(follow + (1 - t) * ends[:, :1] + t * ends[:, 1:], lo, hi)
        # reweighting cannot find what p never does: a fifth of it stops and turns on the spot
        u[SAMPLES // 5 * 4:, :, :2] = 0
        u[0] = follow
        u = walkable(u)
        p = predict(pose, vel, u, self.gain)
        at = ((p[..., :2] - field.lo) / CELL - 0.5).transpose(2, 0, 1)

        def read(grid):
            return ndimage.map_coordinates(grid, at, order=1, mode="nearest")
        clear = read(field.clear_things)
        here = clear[:, :1]
        J = (NEAR * DT * np.clip((KEEP_OFF + 0.04 - clear) / 0.06, 0, 1)).sum(1) + HIT * ((clear < 0.10) & (clear < here - 0.01)).any(1)
        i, j = np.clip(np.round(at[:, :, -1]).astype(int), 0, np.array(togo.shape)[:, None] - 1)
        gx, gy = np.gradient(ndimage.gaussian_filter(togo, 1.0))
        way = np.arctan2(-gy[i, j], -gx[i, j])
        J = J + read(togo)[:, -1] + FACE * 0.5 * (1 - np.cos(p[:, -1, 2] - way))
        if edge is not None:
            e = read(edge)
            J = np.where(((e < 0.15) & (e < e[:, :1] - 0.005)).any(1), np.inf, J)
        if not np.isfinite(J).any():
            return None
        w = np.exp(-(J - J.min()) / LAMBDA)
        return walkable((w[:, None] * u[:, 0]).sum(0) / w.sum())
