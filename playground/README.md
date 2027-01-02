# SoCCat playground

An interactive real-time simulation of SoCCat that a human pokes at in the browser and an LLM drives
through tools. The physics is the deployment-rehearsal setup (plain CPU MuJoCo, BAM XL330 servo
model, the training's 15–30 ms command delay, a 50 Hz policy), so what works here is what the
exported ONNX does outside the training simulator.

**Everything with one command** (`start.py` starts what is asked for, watches it, and Ctrl+C stops all of it):

```
uv run playground/start.py                                   # no options: asks what to start (language model, microphone, camera, mode)
uv run playground/start.py --listen                          # + the language model: type to the robot in the viewer
uv run playground/start.py --listen --voice                  # + the microphone
uv run playground/start.py --listen --camera 0 --copy        # + the laptop camera, starting in copy mode (or --free-play)
uv run playground/start.py --listen --servo hd1910-feetech --seed 42   # any other option goes to run.py
```

`--listen` / `--voice` are `llm/agent.py`'s, `--camera N` is `mimic.py`'s (it needs the MediaPipe Python, see "Copying a
person"). Each program logs to its own file in a folder printed at the start. The separate commands still work:

```
uv run playground/run.py                    # browser viewer http://127.0.0.1:8080 + API http://127.0.0.1:8765
uv run playground/run.py --viewer native    # MuJoCo's own window instead: hold the arrow keys to drive; its keys are listed in the window
uv run playground/run.py --mass-kg 1.15     # robot wearing a "hat"; --plastic-gears for all-plastic servos
```

The v1.5 policies are in the umbrella repository (`MicroSocCat/policies/soccat-v15`), so run this from the `soccat_rl`
submodule of a MicroSocCat checkout. Simulation only: none of them has run on the real robot.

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
  - **Robot's view**: whether objects are known from the simulator (exact) or from **its own eyes**,
    plus a Look around button (see below)
  - **Talk to the robot**: what the agent said, and the **Voice** mode: Off, Always listening, or
    Hold to talk (a button you hold while speaking). Needs `agent.py --voice`.
  - **Try to get up after a fall** (needs get-up motions, see below) and **Reset if it stays down**

## Sitting

"Sit" / "crouch" (or the **Sit (crouch)** button) stops the robot and lowers it into the crouch sit, where it stays.
"Stand up", or any walking command, brings it back up.
The default policy, `v15-unasked`, walks, sits, pushes and gets up with one network; stairs and kicks are separate models, swapped in for `climb` and `kick`. With the older walkers the playground switches to the
separate crouch-sit policy. Only the crouch sit: the rump sit policy failed its evaluation.

## Pushing things

**Kicking, pushing and chasing anything.** "Kick the screwdriver", "push the mug", "chase the can": every skill
works on any object the robot perceives, from what perception reports (where it is, how big it looks), never from
the simulator's catalogue. With the robot's own eye that is the camera's measurement; with exact positions, the
object's real shape as it lies. The kick puts a low thing (under 4.5 cm) inside the foot's reach (the foot gets 5 cm
ahead of the trunk centre; the shell's front is at 7 cm from 6 cm up), lines up at most twice and then kicks from
where it is, and counts a kick as done whatever the object does; if the foot did not reach it, it bumps it with its
body. Measured over 3 starts each: every kick moved its object, small cube 0.24-0.45 m, screwdriver 0.07-0.24, cube
0.07-0.15, crate 0.02-0.16, balls 1.9-2.5. "Chase" (the **Chase the ball** button, or `chase_ball` with `id`) kicks
it, finds it and kicks it again until you say stop; without a name, the nearest thing labelled a ball. The
`screwdriver` prop (17 cm, 45 g) is there to try something that is not a toy.

"Push the crate" keeps pushing until you say or type **stop** ("stop" acts at once, without waiting for the LLM; the
Stop button does the same). "Push it a bit" / "push it 50 cm" pushes that far. If the object slips away or the robot
falls, it lines up again and carries on. Without the LLM: **Keep pushing the nearest** in the objects folder.

Bigger props: `crate` (16 cm, 150 g), `big_crate` (20 cm, 250 g), `big_ball` (14 cm, 60 g). Props slide with friction
0.35 (it was 1.0). Pushing until stopped, 40 s from three starts each: crate, big_crate and the 5 cm cube 15-16 cm/s, balls
7-10, big_box 2-9 (it wedges under the front of the shell and the feet knock it aside; then the robot lines up again),
3 cm small_cube about 3 (it is pushed in front of one foot: between the feet they step over it).

## After a fall: get up instead of reset

The default policy gets up by itself; the other v1.5 walkers hand over to the trained policy `v15-getup`: the robot settles 1 s, the policy runs until it is upright, then
the walker takes over; up to 5 tries. Robot folder -> **Lay it down and let it get up** tries it from each position
(API: `lay_down {"pose": "face_up"}`). The floor is firm by default, as that policy was trained; `--soft-floor` gives
MuJoCo's default contacts. Simulation only: getting up loads the head with about 45 N and the arms with about 65 N, and
a fall itself with about 200 N; do not run it on the robot yet.

Without that policy, open-loop motions are used:

`playground/getup/best-<pose>.npz` holds open-loop get-up motions found by
`scripts/soccat_getup_search.py` (one per start pose: face_down, face_up, side, rump_sit; side is
mirrored for the other side). After a fall the playground works out how the robot is lying, plays
the matching motion, then hands back to the walking policy. It tries 3 times, then resets if "Reset if
it stays down" is on. Only files with `ok = True` (or "force" in the name) are loaded. With no files
the checkbox is disabled and falls reset as before. The motions were found in MuJoCo Warp and played
here in CPU MuJoCo, so check they still work after copying them in.

## Waving, and free play

The main model is one-sided: as trained it slides 6-12 cm when it waves its right arm, freezes when told to step left,
and does not walk with its head turned more than 10-20 degrees right. The other side of each works. So the playground runs it as
its own mirror image (inputs and joint targets swapped left-right, `one_sided` in `policies_v15.json`) for those. Waves
then slide 1-3 mm with either arm, and it side-steps both ways at about half the asked speed.

**Walk straight (hold heading)**: told to walk without turning, the playground steers it back to the way it faced. The bare
model curves about 2 deg/s at 0.18 m/s and 4 at 0.25; held, it stayed within about 2 deg, and 2-8 cm to the side after 10 s.
Walking backwards it sometimes falls into a spinning gait (bare: 3 of 10 starts at 0.10 m/s, 6 of 10 at 0.15). The hold
only slows that spin. The heading is the simulator's exact one; a real robot's would drift with its gyro.

- **Wave**: button, "wave" (text or voice), or `POST /wave`. A fixed arm motion, not trained; works standing and sitting.
- **Raise a hand**: button or `POST /raise_hand {"arm": "left"}`. Up for about 2 s, then back down.
- **Wave when someone looks at it**: it waves after about 2.5 s of being looked at, once per look. "Someone" is the viewer's
  camera (in front, within 2 m, robot near the middle of the screen), or a real camera while `mimic.py` runs.
- **Kick**: "Kick the nearest ball" button, "kick the red ball" (text or voice), or `POST /kick {"id": "ball_red"}`
  (optional `direction_deg`, `to`, `foot`). It lines the ball up with a foot and runs the trained kick `v15-kick`.
- **Chase the ball** (button or `POST /chase_ball`): finds a ball, kicks it and looks for it again until stopped, or until
  none is in sight.
- **Look** (`POST /look {"yaw_deg": 30, "pitch_deg": 0}`): points the head for some seconds. While walking it turns
  at most 17 deg to the right: the trained walker freezes with its head further that way (to the left is fine).
  With "Keep off edges" on it does not look up while walking.
- **Greet people**: "Put the person 2 m ahead", then "Greet people" (`POST /people`, `POST /greet_people`). It looks around,
  walks up to about 0.5 m from someone it knows, waves and says the name, and backs off; it only waves at a stranger. The
  people are stand-ins and their detection is simulated (`greeter.py`): nothing recognises a real face yet.
- **Edges**: "Put the robot on a table" to try it. Any walk stops before an edge (`ledge.py`), while small steps down (8 mm)
  are walked over with the stairs walker. It uses only a simulated 8x8 distance sensor in the head, which sees the floor from
  45 cm ahead, so it remembers the floor it has seen. It does not help against shoves, or an edge close behind a robot that
  has not looked there.
- **Steps**: "Put steps in front of the robot", then "Climb", "climb the stairs" (text or voice) or `POST /climb`: onto the
  platform, and from there down the far side. Three 8 mm steps each way. The stairs walker `v15-stairs` drives while on the
  steps, then the main model takes over again (also after a fall). It is told where the steps are; it does not see them.
  "Stairs walking" drives with the stairs walker all the time, to steer over the steps by hand.
- **Free play**: tick the box or say "do your own thing". While nobody asks for anything, the language model picks the next
  action from what is possible right now. Commands go first; "stop" ends it. Needs `agent.py`. About 4 of 5 turns go to people
  and toys, if it knows of any: greet a person its camera saw, wave at you or copy you for 15 s when you look at it (copying needs
  `mimic.py`), push a crate or cube, kick a small ball. Other turns it looks around, walks a bit or sits. The switch
  "Copy the person" ends free play, and the other way round. It stays within 2.5 m of where it was told to play.

## Seeing through its eyes

With "Objects known from: Its own eyes" (or `POST /perception {"mode":"eye"}`), the state and every
behaviour use only what the head camera has seen, never the simulator's list. `perception.py`
renders the eye camera with depth at 4 Hz and:
1. turns depth into 3D points and drops the floor;
2. keeps strongly coloured pixels and groups them into blobs per colour;
3. picks the kind from the blob's height above the floor;
4. places it in the world.

Remembered objects keep their last position while out of view. An object that should be in view but
isn't there for 3 looks is forgotten. When asked about a colour it hasn't seen, the agent looks
around first.

Measured with 6 props: 5 of 6 found in one look (the one behind it can't be seen); all 6 found with
correct labels after one turn (`look_around`); position error 0.3–1.5 cm. In eye mode, walking to a
cube and pushing it 0.3 m moved it 0.25 m. The robot can't see the floor closer than about 0.22 m,
so after a push it backs off to look again before reporting.

Limits:
- detection is by colour and height only, so two props of the same kind and colour count as one;
- the robot's own body isn't coloured, so it is ignored;
- a real robot would need a trained detector; this is a stand-in that only uses the image.

**YOLO-World (optional).** `--detector yolo-world` swaps the colour blobs for Ultralytics
`yolov8s-worldv2`. The default install does not need it. Extra packages: `ultralytics`, CPU `torch`,
and the CLIP package Ultralytics installs on first run. Weights download to `~/.cache/soccat-yolo/`
(or `SOCCAT_YOLO_WEIGHTS`); do not commit them.

*Licence:* Ultralytics is AGPL-3.0, while this repo is Apache-2.0. It is optional and not vendored here;
whether its licence is acceptable is worth a team decision before relying on it.

```
uv run playground/run.py --viewer none --detector yolo-world --yolo-queries "blue ball,red cube"
curl -XPOST localhost:8765/perception -d '{"mode":"eye","detector":"yolo-world","queries":["blue ball"]}'
curl -XPOST localhost:8765/find -d '{"query":"blue ball","look":false}'
curl -XPOST localhost:8765/go_to_object -d '{"id":"ball_blue","wait":true}'
```

YOLO-World is queried with text classes, then each box is placed with the same depth unprojection as
the colour detector, so `ObjectMemory`, `find` and `go_to_object` see the same detection dicts.
`find` adds its query to the classes only while it looks, and keeps the object memory. An object found that
way keeps its last seen position; add the query to `queries` to keep tracking it.
Known playground prop queries keep ids such as `ball_blue`. Other queries (`bottle`, `cup`, `person`)
keep that name as the kind and id, and are not remapped onto a cube or ball by height.
On the playground's flat-coloured primitives it is weaker than the colour blobs (balls are the
easiest; small cubes and the screwdriver are often missed). Real photos such as Ultralytics'
`bus.jpg` still detect people and the bus. `playground/eval_real_photos.py` compares 2D
boxes only on a small cached COCO val2017 subset (`--download-coco` fetches it, ~240 MB).

## Copying a person (arms and head)

`mimic.py` follows a person on a camera with MediaPipe pose landmarks and turns their arms and head
into shoulder pitch/roll, neck yaw and head pitch. It streams these to `/upper_pose`. The
playground slews the head and arms at 4 rad/s and hands them back 1 s after the stream stops.
While copying, the robot **stands still**: walking, turning and walk-type actions are refused until
copying is turned off (waving, sitting and standing up still work), and the copy model `v15-copy`
keeps the legs and balance. It was trained with wild arm swings: in simulation it did not fall in
4 min of random arm swings while standing, where the main model fell 28 times. It is not the walker
because it walks only about 60% as far with its arms moving and does not side-step from standstill. Turn on **Copy the person** in the viewer (or `POST /mimic`), then:

```
uv venv --python 3.12 ../../llm/mimic-venv
uv pip install --python ../../llm/mimic-venv/bin/python mediapipe opencv-python-headless
curl -L -o ../../llm/models/mimic/pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
../../llm/mimic-venv/bin/python -I playground/mimic.py --camera 0     # or --video clip.mp4, --image photo.jpg
```

Behaviour:
- It mirrors by default (raise your right arm, it raises its left); `--no-mirror` copies side for side.
- The first second with a face sets your level head pitch.

What was checked:
- Synthetic poses (arms down, forward, out, up, mixed) map to the right joints and signs.
- On MediaPipe's test photo (arms straight out) it gave 74–76° of shoulder roll on both arms. The head
  turn was too small (17° for a face in near-profile).
- In the sim, holding arms up, out or back, a turned head, and waving all stayed upright standing
  (≤ 5° tilt) and walking (≤ 15°). Arms posed slow walking slightly (0.18 vs 0.2 m/s). A head turned
  80° stops forward walking.
- Not yet tested with a live camera.

It copies poses, not whole-body actions. Copying legs or steps would need a policy trained to track a
retargeted reference (as the walker tracks its gait), which is research work.
`set_arms_head` (MCP) / `POST /upper_pose {"pose": {...}, "hold": true}` sets gestures directly.

## Voice

`agent.py --voice` (typed text works too) records the microphone (pw-record or arecord) and transcribes it with
whisper.cpp's `whisper-server` on :8082, which it starts itself. You need:
- `whisper.cpp` in the `llm` folder next to the MicroSocCat checkout, built with the `whisper-server` target;
- its `models/ggml-base.en.bin`.

The commands are in MicroSocCat's `docs/setup.md`, "Playground". Linux only.

The viewer sets the mode:
- **Always listening**: energy-based speech detection cuts each utterance out of the stream.
- **Hold to talk**: only what you say while holding the button.

Transcripts go to the agent like typed text (logged as `human (voice)`).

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
| `push_object` | Walk behind an object and push it a distance in a direction or to a point. |
| `look_around`, `set_perception` | Turn in place to scan the room; switch between exact objects and "own eyes" objects. |
| `push_robot`, `set_pusher`, `reset_robot`, `set_camera` | Shove the robot, place the pusher sphere, stand the robot back up, move the viewer camera. |

The same API is plain HTTP + JSON for scripts. Some examples:

```
curl -XPOST localhost:8765/walk_to -d '{"x":0.5,"y":0.2,"wait":true}'
curl localhost:8765/image?view=eye -o eye.png
```

The full list of routes is in `api.py`.

## Where am I: floor odometry (prototype)

`floor_odometry.py` estimates where the robot is from what the real robot has: the eye camera, the IMU board's
orientation (no acceleration) and the joint angles. The joint angles and the IMU orientation give the camera's height
over the floor and where it points, head turns included. Corners on the floor are tracked between frames, and each
one cut with the floor plane says how far the camera moved. The robot's runtime today only adds up the commanded speed
(`control.py`), which cannot see slipping, shoves or a wrong speed gain.

```bash
uv pip install opencv-python-headless        # not a dependency of the repo
MUJOCO_GL=egl PYTHONPATH=src:playground python playground/eval_floor_odometry.py --floor textured
```

`eval_floor_odometry.py` walks the robot along test routes and compares both estimates with the simulated truth.
`--floor textured` swaps the checkerboard for a fine wood-like texture, closer to a real floor; `--floor checker`
keeps the playground's big repeating tiles, a hard case. Final error as a share of the distance walked (2027-01-02,
20 frames/s, 320x240):

| Route | Path | Floor odometry, textured | Floor odometry, checker | Dead reckoning |
|---|---|---|---|---|
| straight | 3.1 m | 1.2% | 2.9% | 1.9% |
| arc | 3.6 m | 0.6% | 1.0% | 2.0% |
| square | 4.1 m | 0.1% | 0.1% | 1.4% |
| sidestep | 3.1 m | 0.6% | 0.9% | 3.8% |
| head_sweep (head turning while walking) | 3.6 m | 1.0% | 1.9% | 2.5% |
| pushed (three 4 N sideways shoves) | 1.7 m | 1.2% | | 5.7% |
| props (boxes beside the path) | 2.7 m | 0.7% | | 2.3% |

Worst error along the way, textured floor: 2-4 cm for floor odometry, up to 0.41 m for dead reckoning (sidestep).
Dead reckoning has it easy here: its forward gain (0.92) was measured in this simulator. An update takes about 2 ms on
one laptop core. At 10 frames/s or 160x120 it still beats dead reckoning, except with the head turning fast.

Limits: a flat floor with some texture (steps, the table and blank floors are not handled); it drifts slowly like any
odometry (no map); on the robot the IMU heading drifts too (`--yaw-drift-deg-min` simulates it); not in the runtime
yet.

## Adding a policy (or a better algorithm later)

`policies.json` lists the named policies; the `default` key picks the one used at start-up.
- **An ONNX policy**: add `{"name", "onnx", "description", "limits"}`.
  - 68-D inputs are today's layout (`docs/obs_contract.md`).
  - Older policies still run: 67-D without the gait clock, 69-D with it.
- **Something that isn't an ONNX velocity policy** (a different observation, a model-based
  controller, a student net): write a class with `reset()` and `act(signals, cmd) -> 16 joint
  offsets from STAND`. The interface is described at the top of `policies.py`. Register it as
  `{"name": ..., "python": "module:Class"}`.
- **A folder of ONNX files**: pass `--policy-dir DIR` to offer every `*.onnx` in it.

## Known limits

- The policies are velocity walkers. Getting up uses open-loop motions (above), not a policy. The
  robot can't kick or pick things up; it pushes objects by walking into them. 3 cm cubes slip
  between the feet.
- Heading drifts ~1°/s when walking open loop. `walk_to` and `go_to_object` correct for it.
- The viewer draws a grid instead of the checkered floor (an mjviser choice). Spare props are parked
  30 m away, at x ≈ −30, y = 30.
