"""MCP server that lets an LLM (Claude Code, Claude Desktop, ...) drive the running playground.

It is a thin client of the playground's localhost API, so start the playground first:
    uv run playground/run.py
and register this server, e.g. for Claude Code (from the soccat_rl directory):
    claude mcp add soccat-sim -- uv run --no-project --python 3.12 --with mcp python playground/mcp_server.py
Set SOCCAT_PLAYGROUND_URL if the API is not on http://127.0.0.1:8765.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as FastMCP
    from mcp.server.mcpserver.utilities.types import Image
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP, Image

URL = os.environ.get("SOCCAT_PLAYGROUND_URL", "http://127.0.0.1:8765")
mcp = FastMCP("soccat-sim", instructions=(
    "Controls a simulated SoCCat walking robot (a ~25 cm cat-shaped biped) in a MuJoCo playground the human "
    "is watching. Start with describe_world, then get_state. Positions are metres in the world frame (z up) "
    "unless a tool says frame='robot' (x forward, y left). The 'camera' in get_state is the human's viewpoint: "
    "use it to resolve 'left', 'in front of me', etc. Use get_image to look at the scene. Prefer walk_to / "
    "go_to_object (closed loop) over raw walk commands for reaching places."))


def _call(method: str, path: str, body: dict | None = None, raw=False, timeout=120):
    data = None if body is None else json.dumps({k: v for k, v in body.items() if v is not None}).encode()
    req = urllib.request.Request(URL + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = r.read()
    except urllib.error.HTTPError as e:
        return {"error": json.loads(e.read() or b"{}").get("error", str(e))}
    except urllib.error.URLError as e:
        return {"error": f"playground not reachable at {URL} ({e.reason}); is `uv run playground/run.py` running?"}
    return payload if raw else json.loads(payload)


@mcp.tool()
def describe_world() -> dict:
    """Static facts: the robot, coordinate frames, realistic speeds, object kinds/ids, available policies."""
    return _call("GET", "/describe")


@mcp.tool()
def get_state() -> dict:
    """Live state: robot pose/velocity/fallen, current command and behaviour, policy, spawned objects
    (with position relative to the robot), pusher sphere, the human's camera pose, recent events."""
    return _call("GET", "/state")


@mcp.tool()
def get_image(view: str = "user", width: int = 640, height: int = 480):
    """Render the scene. view: 'user' = exactly what the human sees in the viewer, 'eye' = the robot's head
    camera (forward-looking), 'top' = overhead around the robot (image up = +y world), 'follow' = from behind
    the robot."""
    png = _call("GET", f"/image?view={view}&width={width}&height={height}", raw=True)
    if isinstance(png, dict):
        return png
    return Image(data=png, format="png")


@mcp.tool()
def walk(vx: float = 0.0, vy: float = 0.0, wz: float = 0.0, duration: float = 2.0, wait: bool = True) -> dict:
    """Open-loop velocity command for `duration` s: vx forward m/s, vy left m/s, wz turn-left rad/s.
    Realistic: |vx| 0.05-0.25, |vy| <= 0.09, |wz| <= 0.85. With wait, returns when finished."""
    return _call("POST", "/command", {"vx": vx, "vy": vy, "wz": wz, "duration": duration, "wait": wait,
                                      "timeout": duration + 5})


@mcp.tool()
def walk_to(x: float, y: float, heading_deg: float | None = None, frame: str = "world",
            speed: float = 0.2, dont_stop: bool = False, wait: bool = True, timeout: float = 90.0) -> dict:
    """Walk (closed loop) to a floor point, around what is in the way, optionally ending at a heading. frame='world' or 'robot'
    (x forward, y left of where the robot stands now; heading then relative to the current heading).
    dont_stop: if it falls, get up and carry on."""
    return _call("POST", "/walk_to", {"x": x, "y": y, "heading_deg": heading_deg, "frame": frame, "speed": speed,
                                      "dont_stop": dont_stop, "wait": wait, "timeout": timeout})


@mcp.tool()
def go_to_object(object_id: str, standoff: float = 0.12, dont_stop: bool = False, wait: bool = True, timeout: float = 90.0) -> dict:
    """Walk up to an object, around what is in the way (stopping `standoff` m short of its surface) and face it. To push an
    object, go to it with a small standoff, then walk forward into it."""
    return _call("POST", "/go_to_object", {"id": object_id, "standoff": standoff, "dont_stop": dont_stop, "wait": wait, "timeout": timeout})


@mcp.tool()
def find_object(kind: str | None = None, color: str | None = None, approach: bool = True, radius: float = 3.0,
                wait: bool = True, timeout: float = 300.0) -> dict:
    """Search for something by kind (ball, cube, crate, ...) and / or colour and walk up to it, around walls and other things.
    Made for set_perception('eye'), where the robot only knows what it has seen: it looks all around, then goes to where most
    floor not looked at yet comes into view, up to `radius` m from here. approach=False: only find it. The id it found is in
    behaviour.params.found, for go_to_object, push_object or kick afterwards. Fails when there is nothing left to look at."""
    return _call("POST", "/find", {"kind": kind, "color": color, "approach": approach, "radius": radius, "wait": wait,
                                   "timeout": timeout}, timeout=timeout + 10)


@mcp.tool()
def place_walls(walls: list[dict]) -> dict:
    """Put out walls 40 cm high, replacing those there: [{"x", "y", "yaw_deg", "length"}], centre and direction, at most 12.
    An empty list takes them away."""
    return _call("POST", "/walls", {"walls": walls})


@mcp.tool()
def sit(wait: bool = True) -> dict:
    """Sit down (a low crouch) and stay there until stand_up or any walking command."""
    return _call("POST", "/sit", {"wait": wait, "timeout": 20})


@mcp.tool()
def stand_up(wait: bool = True) -> dict:
    """Stand up from sitting."""
    return _call("POST", "/stand_up", {"wait": wait, "timeout": 20})


@mcp.tool()
def wave(arm: str = "right", wait: bool = True) -> dict:
    """Wave hello with the left or right arm (about 3 s), standing or sitting."""
    return _call("POST", "/wave", {"arm": arm, "wait": wait, "timeout": 15})


@mcp.tool()
def raise_hand(arm: str = "right", wait: bool = True) -> dict:
    """Hold the left or right arm up for about 2 s, then lower it; standing or sitting."""
    return _call("POST", "/raise_hand", {"arm": arm, "wait": wait, "timeout": 15})


@mcp.tool()
def push_object(object_id: str, distance: float = 0.2, direction_deg: float | None = None, frame: str = "robot",
                to_x: float | None = None, to_y: float | None = None, until_stopped: bool = False,
                dont_stop: bool = False, wait: bool = True, timeout: float = 120.0) -> dict:
    """Push a spawned object along the floor, closed loop: the robot walks around behind it, lines up and
    keeps it centred while walking. Direction: to_x/to_y = a world point to push it to; else direction_deg
    (frame='robot': relative to the robot's heading, + = left; 'world': absolute); else straight away
    from the robot. until_stopped=True ignores distance and keeps pushing (returns at once) until stop.
    Best with crate, big_crate and cube; 3 cm small cubes slip between the feet."""
    body = {"id": object_id, "distance": distance, "direction_deg": direction_deg, "frame": frame,
            "until_stopped": until_stopped, "dont_stop": dont_stop, "wait": wait, "timeout": timeout}
    if to_x is not None and to_y is not None:
        body["to"] = [to_x, to_y]
    return _call("POST", "/push_object", body, timeout=timeout + 10)


@mcp.tool()
def kick(ball_id: str | None = None, direction_deg: float | None = None, frame: str = "robot",
         to_x: float | None = None, to_y: float | None = None, foot: str | None = None, wait: bool = True) -> dict:
    """Kick a ball: walk up behind it, line it up with a foot and kick (about 1 m/s, it rolls several metres).
    Without ball_id: the nearest ball. Direction as in push_object. foot: left, right, or the handier one."""
    body = {"id": ball_id, "direction_deg": direction_deg, "frame": frame, "foot": foot, "wait": wait, "timeout": 70}
    if to_x is not None and to_y is not None:
        body["to"] = [to_x, to_y]
    return _call("POST", "/kick", body, timeout=80)


@mcp.tool()
def chase_ball(kicks: int | None = None, wait: bool = True) -> dict:
    """Look for a ball, walk to it, kick it and look for it again, until stopped, none is in sight, or `kicks` times."""
    return _call("POST", "/chase_ball", {"kicks": kicks, "wait": wait, "timeout": 120}, timeout=130)


@mcp.tool()
def place_person(name: str = "Ada", x: float | None = None, y: float | None = None, yaw_deg: float | None = None,
                 height_m: float = 1.2, remove: bool = False) -> dict:
    """Put a stand-in person (Ada, Ben: enrolled; stranger: not) at world x, y; default 2 m ahead, facing the robot."""
    return _call("POST", "/people", {"name": name, "x": x, "y": y, "yaw_deg": yaw_deg, "height_m": height_m, "remove": remove})


@mcp.tool()
def greet_people() -> dict:
    """Look for people and greet them until stopped: enrolled ones by name from 0.5 m, others with a wave from afar."""
    return _call("POST", "/greet_people", {})


@mcp.tool()
def look(yaw_deg: float = 0.0, pitch_deg: float = 0.0, seconds: float = 5.0) -> dict:
    """Point the head: yaw + = left, pitch + = down (it moves -15..10 deg), for some seconds, also while walking."""
    return _call("POST", "/look", {"yaw_deg": yaw_deg, "pitch_deg": pitch_deg, "seconds": seconds})


@mcp.tool()
def place_table(remove: bool = False) -> dict:
    """Put the robot on a table (2.6 x 1.4 m) it could fall off, or take the table away. Walks stop before its edge."""
    return _call("POST", "/table", {"remove": remove})


@mcp.tool()
def place_steps(x: float | None = None, y: float | None = None, yaw_deg: float | None = None, remove: bool = False) -> dict:
    """Put out the steps to climb (three of 8 mm, a platform, three down), centre at world x, y; default: 0.4 m ahead of
    the robot. remove=True takes them away."""
    return _call("POST", "/steps", {"x": x, "y": y, "yaw_deg": yaw_deg, "remove": remove})


@mcp.tool()
def climb(dont_stop: bool = False, wait: bool = True) -> dict:
    """Climb the steps onto the platform; called on the platform: down the far side. Swaps in the stairs walker."""
    return _call("POST", "/climb", {"dont_stop": dont_stop, "wait": wait, "timeout": 130}, timeout=140)


@mcp.tool()
def set_arms_head(pose: dict, hold: bool = True) -> dict:
    """Pose the head and arms while the walking policy keeps balance (gestures: wave, point, arms up).
    pose: absolute joint angles in rad for any of neck_yaw (+ left, +-1.57), head_pitch (+ nod down,
    -0.26..0.17), left/right_shoulder_pitch (+ arm forward, -2.44..2.62; 2.6 = straight up),
    left/right_shoulder_roll (+ arm out, -0.14..1.75). An empty pose hands them back to the policy.
    Measured: standing stays within 5 deg of upright in every pose; walking works with arms posed but a
    head turned 80 deg stalls forward walking."""
    return _call("POST", "/upper_pose", {"pose": pose, "hold": hold})


@mcp.tool()
def mimic(on: bool = True) -> dict:
    """Copy the person's arms and head (needs playground/mimic.py running with a camera). The robot stands still
    while copying: walking is refused until mimic(on=False)."""
    return _call("POST", "/mimic", {"on": on})


@mcp.tool()
def look_around(turns: float = 1.0, wait: bool = True) -> dict:
    """Turn in place (0.5 rad/s) so the head camera sweeps the room. In 'eye' perception mode this is how
    the robot finds objects it has not seen yet."""
    return _call("POST", "/look_around", {"turns": turns, "wait": wait, "timeout": 60})


@mcp.tool()
def set_perception(mode: str = "eye", forget: bool = False) -> dict:
    """mode='eye': object lists and behaviours use only what the robot's head camera has seen (colour + depth
    detection, remembered where last seen; get_state objects then carry seen_s_ago). mode='truth': the
    simulator's exact positions. forget=True clears the robot's object memory."""
    return _call("POST", "/perception", {"mode": mode, "forget": forget})


@mcp.tool()
def turn(heading_deg: float, relative: bool = True, wait: bool = True) -> dict:
    """Turn in place: by heading_deg (relative=True, positive = left) or to an absolute world yaw."""
    return _call("POST", "/turn", {"heading_deg": heading_deg, "relative": relative, "wait": wait, "timeout": 20})


@mcp.tool()
def stop() -> dict:
    """Stop: cancel the current behaviour and stand still."""
    return _call("POST", "/stop", {})


@mcp.tool()
def reset_robot(x: float | None = None, y: float | None = None, yaw_deg: float | None = None) -> dict:
    """Stand the robot back up (after a fall). Without arguments it stays where it is."""
    return _call("POST", "/reset", {"x": x, "y": y, "yaw_deg": yaw_deg})


@mcp.tool()
def list_policies() -> dict:
    """Walking policies that can be switched to, with descriptions; marks the current one."""
    return _call("GET", "/policies")


@mcp.tool()
def switch_policy(name: str) -> dict:
    """Switch the walking policy (takes effect immediately, mid-walk)."""
    return _call("POST", "/policy", {"name": name})


@mcp.tool()
def spawn_object(kind: str = "cube", x: float | None = None, y: float | None = None, frame: str = "robot",
                 color: str | None = None, z: float | None = None) -> dict:
    """Spawn an object: kind crate (16 cm) | big_crate (20 cm) | big_box (10 cm) | cube | small_cube | ball | big_ball. Position in frame 'robot' (default; x forward,
    y left) or 'world'; omitted = 25 cm in front of the robot. z above the floor drops it. Returns its id."""
    return _call("POST", "/spawn", {"kind": kind, "x": x, "y": y, "z": z, "frame": frame, "color": color})


@mcp.tool()
def remove_object(object_id: str) -> dict:
    """Remove a spawned object."""
    return _call("POST", "/remove", {"id": object_id})


@mcp.tool()
def clear_objects() -> dict:
    """Remove every spawned object."""
    return _call("POST", "/clear", {})


@mcp.tool()
def move_object(object_id: str, x: float, y: float, z: float | None = None) -> dict:
    """Teleport a spawned object to a world position."""
    return _call("POST", "/move_object", {"id": object_id, "x": x, "y": y, "z": z})


@mcp.tool()
def push_robot(fx: float, fy: float, frame: str = "robot", duration: float = 0.15) -> dict:
    """Shove the robot's body with a force in newtons for `duration` s (frame 'robot': fx forward,
    fy left; or 'world'). ~5 N is a nudge; ~15 N for 0.2 s usually knocks it over."""
    return _call("POST", "/push", {"fx": fx, "fy": fy, "frame": frame, "duration": duration})


@mcp.tool()
def set_pusher(x: float | None = None, y: float | None = None, z: float = 0.08, enabled: bool = True) -> dict:
    """Place the pusher sphere (6 cm, solid; the human usually drags it) at a world point, or disable it."""
    if not enabled:
        return _call("POST", "/pusher", {"enabled": False})
    return _call("POST", "/pusher", {"position": [x, y, z]})


@mcp.tool()
def set_camera(position: list[float], look_at: list[float]) -> dict:
    """Move the human's viewer camera (world coordinates). Use sparingly: the human is using it."""
    return _call("POST", "/camera", {"position": position, "look_at": look_at})


if __name__ == "__main__":
    mcp.run()
