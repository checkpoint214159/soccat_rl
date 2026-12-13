# SoCCat playground (PROTOTYPE, local only)

An interactive real-time simulation of SoCCat that a human pokes at in the browser and an LLM drives
through tools. The physics is the deployment-rehearsal setup (plain CPU MuJoCo, BAM XL330 servo
model, the training's 15–30 ms command delay, a 50 Hz policy), so what works here is what the
exported ONNX does outside the training simulator.

```
uv run playground/run.py                    # browser viewer http://127.0.0.1:8080 + API http://127.0.0.1:8765
uv run playground/run.py --viewer native    # MuJoCo's own window instead (double-click a body, Ctrl+right-drag to push it)
uv run playground/run.py --mass-kg 1.15     # robot wearing a "hat"; --plastic-gears for all-plastic servos
```

Built on existing software: [viser](https://viser.studio) + `mjviser` (the MuJoCo→browser bridge
mjlab's own viewer uses), MuJoCo's native viewer, and the MCP Python SDK.

## In the viewer

- **Pusher sphere**: a 6 cm solid sphere. Drag its handle (arrows / plane squares) into the robot or
  objects. Clicking the floor moves it there. Its height is in the sidebar.
- **Click on the floor does**: place pusher / walk robot here / spawn object here / nothing.
- Sidebar:
  - policy dropdown (hot-swap mid-walk)
  - manual drive sliders and Stop
  - spawn / clear objects
  - stand up and reset
  - push buttons
  - "camera follows robot", pause, sim speed
  - a log of what the LLM did

## For the LLM

`mcp_server.py` exposes the API as MCP tools. Register it once, e.g. for Claude Code (run from
`soccat_rl/`):

```
claude mcp add soccat-sim -- uv run --no-project --python 3.12 --with mcp python playground/mcp_server.py
```

Then start the playground and ask Claude things like "walk to the red cube and push it 20 cm" or
"put a ball to my left and go around it".

| Tool | What it does |
|---|---|
| `describe_world` | Static facts: frames, realistic speeds, object kinds, policies. |
| `get_state` | Robot pose, velocity and fallen flag; command and behaviour; policy; objects (also relative to the robot); pusher; the **human's camera** (pose, view direction, screen-right direction, where the robot is on their screen); recent events. |
| `get_image(view)` | `user` = exactly what the human sees, `eye` = the robot's head camera, `top`, `follow`. |
| `walk_to`, `go_to_object`, `turn` | Closed-loop behaviours on top of the policy. They wait for completion and report done or failed. |
| `walk` | Raw timed velocity command. |
| `stop` | Cancel the behaviour and stand still. |
| `switch_policy`, `list_policies` | Change or list the walking policy. |
| `spawn_object`, `move_object`, `remove_object`, `clear_objects` | Manage props: cube, small_cube, big_box, ball; ids are `<kind>_<colour>`. |
| `push_robot`, `set_pusher`, `reset_robot`, `set_camera` | Shove the robot, place the pusher sphere, stand the robot back up, move the viewer camera. |

The same API is plain HTTP + JSON for scripts. Some examples:

```
curl -XPOST localhost:8765/walk_to -d '{"x":0.5,"y":0.2,"wait":true}'
curl localhost:8765/image?view=eye -o eye.png
```

The full list of routes is in `api.py`.

## Adding a policy (or a better algorithm later)

`policies.json` lists the named policies; the `default` key picks the one used at start-up.
- **An ONNX policy**: add `{"name", "onnx", "description", "limits"}`.
  - 67-D inputs are plain velocity policies.
  - 69-D inputs get the gait clock (period from the reference gait).
- **Something that isn't an ONNX velocity policy** (a different observation, a model-based
  controller, a student net): write a class with `reset()` and `act(signals, cmd) -> 16 joint
  offsets from STAND`. The interface is described at the top of `policies.py`. Register it as
  `{"name": ..., "python": "module:Class"}`.
- **A folder of ONNX files**: pass `--policy-dir DIR` to offer every `*.onnx` in it.

## Known limits

- The policies are velocity walkers only. They can't stand up after a fall (use reset), kick or pick
  things up. They can push objects only by walking into them.
- Heading drifts ~1°/s when walking open loop. `walk_to` and `go_to_object` correct for it.
- The viewer draws a grid instead of the checkered floor (an mjviser choice). Spare props are parked
  30 m away, at x ≈ −30, y = 30.
