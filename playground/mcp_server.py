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
            speed: float = 0.2, wait: bool = True, timeout: float = 90.0) -> dict:
    """Walk (closed loop) to a floor point, optionally ending at a heading. frame='world' or 'robot'
    (x forward, y left of where the robot stands now; heading then relative to the current heading)."""
    return _call("POST", "/walk_to", {"x": x, "y": y, "heading_deg": heading_deg, "frame": frame, "speed": speed,
                                      "wait": wait, "timeout": timeout})


@mcp.tool()
def go_to_object(object_id: str, standoff: float = 0.12, wait: bool = True, timeout: float = 90.0) -> dict:
    """Walk up to a spawned object (stopping `standoff` m short of its surface) and face it. To push an
    object, go to it with a small standoff, then walk forward into it."""
    return _call("POST", "/go_to_object", {"id": object_id, "standoff": standoff, "wait": wait, "timeout": timeout})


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
    """Spawn an object: kind cube | small_cube | big_box | ball. Position in frame 'robot' (default; x forward,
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
