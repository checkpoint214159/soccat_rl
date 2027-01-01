"""Localhost JSON API over a SimCore (what the MCP server, scripts or any LLM harness talk to).

GET  /describe /state /policies /camera            -> JSON
GET  /image?view=user|eye|top|follow&width=&height= -> PNG
POST /<action> with a JSON body                     -> JSON   (see ROUTES below)
Errors come back as {"error": "..."} with status 400.
"""

from __future__ import annotations

import json
import time
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from sim import SimCore


def _waited(sim: SimCore, info: dict, body: dict) -> dict:
    if body.get("dont_stop"):           # carry on after a fall
        with sim.lock:
            if sim.behavior is not None and sim.behavior.id == info["id"]:
                sim.behavior.dont_stop = True
    if body.get("wait"):
        info = sim.wait(info["id"], timeout=float(body.get("timeout", 60)))
        st = sim.state()
        return {"behaviour": info, "robot": st["robot"], "objects": st["objects"]}
    return {"behaviour": info}


def _set_perception(sim: SimCore, b: dict) -> dict:
    if b.get("detector"):
        queries = b.get("queries")
        if isinstance(queries, str):
            queries = [q.strip() for q in queries.split(",")]
        sim.set_detector(b["detector"], queries)
    elif b.get("queries") is not None:
        queries = b["queries"]
        if isinstance(queries, str):
            queries = [q.strip() for q in queries.split(",")]
        if sim.detector_name == "yolo-world":
            sim.set_detector("yolo-world", queries)
        else:
            sim.yolo_queries = queries
    if b.get("mode") in ("eye", "truth"):
        sim.perception_mode = b["mode"]
    if b.get("forget"):
        sim.memory.clear()
    return {"mode": sim.perception_mode, "detector": sim.detector_name,
            "queries": sim.yolo_queries, "seen": list(sim.memory.objects)}


def _set_camera(sim: SimCore, b: dict) -> dict:
    if sim.camera_setter is None:
        raise RuntimeError("no viewer is attached that can move the camera")
    sim.camera_setter(b.get("position"), b.get("look_at"))
    return sim.camera_info()


def _mic(sim: SimCore, b: dict) -> dict:
    """Voice input: mode off / listen / hold, the hold-to-talk button (hold = true while pressed) and the
    agent's status line."""
    import time
    if b.get("mode") in ("off", "listen", "hold"):
        sim.mic["mode"] = b["mode"]
    if "hold" in b:
        sim.mic["hold_until"] = time.time() + 0.35 if b["hold"] else 0.0
    if "status" in b:
        sim.mic["status"] = str(b["status"])[:200]
    return _mic_state(sim)


def _mic_state(sim: SimCore) -> dict:
    import time
    return {"mode": sim.mic["mode"], "holding": time.time() < sim.mic["hold_until"], "status": sim.mic["status"]}


ROUTES = {
    "command": lambda s, b: _waited(s, s.set_command(b.get("vx", 0), b.get("vy", 0), b.get("wz", 0),
                                                      b.get("duration", 2.0)), b),
    "stop": lambda s, b: s.stop(),
    "walk_to": lambda s, b: _waited(s, s.walk_to(b["x"], b["y"], b.get("heading_deg"), b.get("frame", "world"),
                                                 b.get("tolerance", 0.05), b.get("speed", 0.2)), b),
    "go_to_object": lambda s, b: _waited(s, s.go_to_object(b["id"], b.get("standoff", 0.12),
                                                           b.get("speed", 0.2)), b),
    "push_object": lambda s, b: _waited(s, s.push_object(b["id"], None if b.get("until_stopped") else b.get("distance", 0.2), b.get("direction_deg"),
                                                         b.get("frame", "robot"), b.get("to"),
                                                         b.get("speed", 0.2)), {**b, "wait": b.get("wait") and not b.get("until_stopped")}),
    "kick": lambda s, b: _waited(s, s.kick(b.get("id"), b.get("direction_deg"), b.get("frame", "robot"), b.get("to"),
                                           b.get("foot")), b),
    "chase_ball": lambda s, b: _waited(s, s.chase_ball(b.get("kicks"), b.get("id")), b),
    "people": lambda s, b: s.place_person(b.get("name", "Ada"), b.get("x"), b.get("y"), b.get("yaw_deg"), b.get("height_m", 1.2),
                                           bool(b.get("remove", False))),
    "greet_people": lambda s, b: _waited(s, s.greet_people(b.get("count")), b),
    "look": lambda s, b: s.look(b.get("yaw_deg", 0), b.get("pitch_deg", 0), b.get("seconds", 5)),
    "table": lambda s, b: s.place_table(bool(b.get("remove", False))),
    "ledge_guard": lambda s, b: s.set_ledge_guard(b.get("enabled", True)),
    "climb": lambda s, b: _waited(s, s.climb(), b),
    "steps": lambda s, b: s.place_steps(b.get("x"), b.get("y"), b.get("yaw_deg"), bool(b.get("remove", False))),
    "stairs_mode": lambda s, b: s.set_stairs_mode(b.get("enabled", True)),
    "look_around": lambda s, b: _waited(s, s.look_around(b.get("turns", 1.0)), b),
    "perception": lambda s, b: _set_perception(s, b),
    "find": lambda s, b: s.find_object(b.get("query") or b.get("name") or b.get("id"), bool(b.get("look", True))),
    "perceive": lambda s, b: {"detections": s.perceive(), "memory": s._objects_info()},
    "turn": lambda s, b: _waited(s, s.turn_to(b["heading_deg"], b.get("relative", False)), b),
    "wait": lambda s, b: s.wait(b.get("id"), float(b.get("timeout", 60))),
    "sit": lambda s, b: _waited(s, s.sit(), b),
    "stand_up": lambda s, b: _waited(s, s.stand_up(), b),
    "wave": lambda s, b: _waited(s, s.wave(b.get("arm", "right")), b),
    "raise_hand": lambda s, b: _waited(s, s.raise_hand(b.get("arm", "right")), b),
    "greet": lambda s, b: {"greet": setattr(s, "greet", bool(b.get("enabled", True))) or s.greet},
    "person": lambda s, b: {"looking": setattr(s, "gaze", (bool(b.get("looking")), time.time())) or s.gaze[0]},
    "free_play": lambda s, b: s.set_free_play(bool(b.get("enabled", True))),
    "get_up": lambda s, b: s.get_up(),
    "lay_down": lambda s, b: s.lay_down(b.get("pose", "face_down")),
    "dont_stop": lambda s, b: {"dont_stop": setattr(s, "dont_stop", bool(b.get("enabled", True))) or s.dont_stop},
    "auto_getup": lambda s, b: {"auto_getup": setattr(s, "auto_getup", bool(b.get("enabled", True))) or s.auto_getup},
    "reset": lambda s, b: s.reset_robot(b.get("x"), b.get("y"), b.get("yaw_deg")),
    "policy": lambda s, b: s.set_policy(b["name"]),
    "push": lambda s, b: s.push(b.get("fx", 0), b.get("fy", 0), b.get("fz", 0), b.get("duration", 0.1),
                                b.get("frame", "world")),
    "pusher": lambda s, b: s.set_pusher(b.get("position"), b.get("enabled")),
    "spawn": lambda s, b: s.spawn(b.get("kind", "cube"), b.get("x"), b.get("y"), b.get("z"),
                                  b.get("frame", "world"), b.get("color")),
    "remove": lambda s, b: s.remove(b["id"]),
    "clear": lambda s, b: s.clear_objects(),
    "move_object": lambda s, b: s.move_object(b["id"], b["x"], b["y"], b.get("z")),
    "camera": _set_camera,
    "utter": lambda s, b: s.hear(str(b.get("text", "")), b.get("source", "")),
    "mic": lambda s, b: _mic(s, b),
    "upper_pose": lambda s, b: s.set_upper_pose(b.get("pose"), bool(b.get("hold", False))),
    "mimic": lambda s, b: s.set_mimic(bool(b.get("on", True)), b.get("seconds")),
    "inbox": lambda s, b: {"text": s.inbox.popleft() if s.inbox else None},
    "agent_note": lambda s, b: (s.log(f"agent: {str(b.get('text', ''))[:300]}"), {"ok": True})[1],
    "say": lambda s, b: (s.log(f'robot says: "{str(b.get("text", ""))[:200]}"'), {"said": b.get("text", "")})[1],
    "pause": lambda s, b: {"paused": setattr(s, "paused", bool(b.get("paused", True))) or s.paused},
    "speed": lambda s, b: {"speed": setattr(s, "speed", float(b["speed"])) or s.speed},
}


def make_handler(sim: SimCore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, payload, ctype="application/json"):
            data = payload if isinstance(payload, bytes) else json.dumps(payload, default=float).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/state":
                    return self._send(200, sim.state())
                if u.path == "/describe":
                    return self._send(200, sim.describe())
                if u.path == "/policies":
                    return self._send(200, {"current": sim.policy.name, "policies": sim.registry.describe()})
                if u.path == "/mimic":
                    return self._send(200, {"on": sim.mimic_on})
                if u.path == "/mic":
                    return self._send(200, _mic_state(sim))
                if u.path == "/camera":
                    with sim.lock:
                        return self._send(200, sim.camera_info())
                if u.path == "/image":
                    png = sim.render(q.get("view", "user"), int(q.get("width", 640)), int(q.get("height", 480)))
                    return self._send(200, png, "image/png")
                self._send(404, {"error": f"no route GET {u.path}"})
            except Exception as e:  # noqa: BLE001
                self._send(400, {"error": f"{type(e).__name__}: {e}"})

        def do_POST(self):
            name = urlparse(self.path).path.strip("/")
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if name not in ROUTES:
                    return self._send(404, {"error": f"no route POST /{name}; routes: {', '.join(ROUTES)}"})
                out = ROUTES[name](sim, body)
                if sim.on_api_action and name not in ("inbox", "agent_note", "mic", "upper_pose"):
                    sim.on_api_action(name, body)
                self._send(200, out)
            except KeyError as e:
                self._send(400, {"error": f"missing or unknown: {e}"})
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self._send(400, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def serve(sim: SimCore, host="127.0.0.1", port=8765) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), make_handler(sim))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
