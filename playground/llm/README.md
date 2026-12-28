# On-board language agent

Lets a person talk to the robot ("go to the red cube and push it a bit") using a small LLM that
could run on the robot's board. The target is the same as Microduck: Radxa Zero 3 (RK3566, 4×
Cortex-A55, 4 GB RAM). Rockchip's NPU LLM runtime (RKLLM) does not support the RK3566, so the
model runs on the CPU with llama.cpp.

## Design

- The model only plans. It turns the sentence into a short program in a fixed command language:

  ```
  move forward|back|left|right M
  turn left|right D
  go OBJ
  push OBJ M
  face OBJ|person
  come
  say TEXT
  stop
  ```

- Existing closed-loop skills (walk-to, go-to-object, turn) do the walking.
- Small models are bad at long JSON, arithmetic and sign conventions, so the command language uses
  direction words, not signed numbers.
- Output is constrained:
  - llama.cpp uses a GBNF grammar (`skills.GRAMMAR`).
  - transformers uses a regex logits processor.
  - Either way, the plan is always well-formed and names only objects in the scene.
- The model sees a short scene line, e.g. `Objects: cube_red 0.42 m ahead-left (+12 deg); ...`
  (nearest first), plus the person's direction and the previous command (so "push it" works).
  - In the playground this comes from ground truth.
  - On the robot it would come from perception: the NPU detector and ToF.
- The system prompt is static so llama-server can keep it cached. Each command then only prefills
  ~40–110 new tokens and generates ~5–15.

## Files

| File | What it is |
|---|---|
| `skills.py` | Command language, parser, grammar, scene summary, executor on the playground API |
| `planner.py` | System prompt; `LlamaServerBackend` (on-board path) and `TransformersBackend` (dev) |
| `agent.py` | The agent process: viewer text box (`--listen`) or `--say "..."`, then plan, then execute |
| `eval_planner.py` | Offline scoring. Test sets: `commands.jsonl` (36), `commands_ood.jsonl` (30, unusual phrasing), `commands_fresh.jsonl` (20, written before the prompt was tuned) |
| `gen_data.py`, `train_sft.py` | Synthetic data and full fine-tune, for the next step (GPU; not run yet) |

## Running

**Default model: the fine-tuned planner v2** (`planner-2b-v2-Q4_0.gguf`, from the private HF repo
`MicroSoCCat/soccat-planner-2b-v2`; 265/269 on all test sets vs 202/223 + 26/30 for the base model). Put it in the
models folder and the agent uses it with the short prompt; without it, or with `--base`, it falls back to
**Qwen3.5-2B Q4_0** (chosen 2026-12-12) with the long prompt. The agent uses it by default and starts
`llama-server` itself (4 threads, port 8081) if none is running. Paths default to
`llm/{llama.cpp,models}` next to the MicroSocCat checkout; override with `SOCCAT_LLM_DIR` or `--gguf`.
First-time setup (build llama.cpp, download the model): MicroSocCat's `docs/setup.md`, "Playground".

```
uv run playground/run.py
python3 playground/llm/agent.py --listen
```

Then type in the viewer's "Talk to the robot" box.

**GPU.** If an official Vulkan build of llama.cpp is unpacked in `$SOCCAT_LLM_DIR/vulkan-test/<version>/`, the agent uses it
(`--cpu` turns that off). On an Intel Arc 140V laptop: 0.17 s per command instead of 0.36 s on 4 CPU cores, also with the
simulator running, same answers scored. The robot's board (RK3566) has a different, weaker GPU: not tested.

**Prompt, 2026-12-20.** 14 more examples, rules for side steps / questions / things it cannot do, whether it is sitting, and a
grammar that only offers what the scene has ("go forward" used to become "go person"). 36 unseen commands
(`commands_heldout2.jsonl`, first try): 23 correct before, 32 after. Cost: the fixed prompt grew from ~610 to ~1250 tokens; it
is read once at start-up and then cached.

## Results so far (2026-12-12)

Q4_0 GGUF, grammar-constrained, 4 threads. Some test-set expectations were relaxed after seeing
outputs: unspecified push distances count as any distance, and turning exactly to a target's bearing
counts as `face`. `commands_fresh` is the cleanest number.

| Model | GGUF | commands | ood | fresh | Notes |
|---|---|---|---|---|---|
| Qwen3.5-2B | 1.2 GB | 81% | 70% | 90% | Best |
| Qwen3.5-0.8B | 0.5 GB | 81% | 67% | 65% | |
| LFM2.5-350M / 1.2B | 0.2 / 0.7 GB | 42% / 19% | 17% / 23% | | Earlier prompt. llama.cpp did not reuse the cached prompt (~400 tokens prefilled every command) |
| Qwen2.5-0.5B | 0.4 GB | 22% | 10% | | Earlier prompt |

## Not done yet

- **Timing on the actual RK3566.** I found no published llama.cpp numbers for it. Run `llama-bench`
  on a board with `-t 4`.
- **Fine-tuning.** A tuned 0.8B model (short prompt, ~110 tokens per example) is the likely
  production choice. Do it on a GPU (cluster), not a laptop CPU.
- **Remaining errors:** "look at" vs "go", relational references ("the one on your right"),
  multi-step counting ("walk a square").
