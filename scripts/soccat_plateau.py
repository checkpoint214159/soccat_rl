"""Has a training run levelled off? Reads the text log (rsl_rl runs and soccat_combine_*.py runs); numpy only.

    python scripts/soccat_plateau.py RUN.out [--patience N] [--final-stage 4500]
Prints a line per goal metric and one verdict line:
  IMPROVING  at least one goal metric still gains
  CURRICULUM a curriculum value moved within the last `patience` iterations, or stages are still to come (--final-stage)
  WORSE      nothing gains and something is dropping, or the terrain sank to its easiest level: look at it
  FLAT       nothing gained for `patience` iterations: stop at a saved checkpoint, or change something
A metric gains when its mean over the last `patience` iterations beats the mean over the `patience` before by more than
3% of the range it has covered so far and by more than twice the noise. Judge by goal metrics, not the total reward.
Default patience: 300 for distillation (soccat_combine), 500 for PPO. Replayed on 27 past runs, 300 stopped PPO runs
while later curriculum stages still brought gains. Flat curves do not prove the robot behaves: the crate freeze of
combine-skills-s1 was invisible here, so test the checkpoint in the playground before keeping it.
"""
import argparse
import re

import numpy as np

# goal metric -> +1 higher is better, -1 lower is better; every one that is in the log is used
GOALS = {r"Episode_Reward/track_(linear|angular)_velocity": 1, r"Episode_Reward/arm_off_rest": 1,
         r"Curriculum/rise/\w+_noassist": 1, r"Curriculum/rise/assist_level": -1,
         r"Episode_Reward/(standing|posture)_composite": 1, r"Episode_Reward/impact_\w+": 1,
         r"Episode_Reward/ball_forward_velocity": 1, r"Curriculum/terrain_levels/\w+": 1,
         r"Episode_Reward/(recovery_success|upright_progress)": 1,
         r"student/(getup_lying|getup_falls|sitting|backwards|stairs_up)": 1, r"student/push_speed": 1,
         r"student/(falls_walk|speed_error)": -1}
COMBINE = {"getup_lying": r"get-up lying ([\d.]+)%", "getup_falls": r"after falls ([\d.]+)%", "falls_walk": r"walk ([\d.]+) sit",
           "sitting": r"sitting ([\d.]+)%", "speed_error": r"speed error ([\d.]+)", "backwards": r"backwards (-?[\d.]+)%",
           "stairs_up": r"stairs up at (-?[\d.]+)%", "push_speed": r"pushing at (-?[\d.]+) m/s"}


def parse(lines):
    """-> {name: (iterations, values)}"""
    out, it = {}, None
    for raw in lines:
        s = re.sub(r"\x1b\[[0-9;]*m", "", raw).strip()
        if m := re.match(r"Learning iteration (\d+)/", s):
            it = int(m[1])
        elif m := re.match(r"it (\d+) bc_rmse", s):
            it = int(m[1])
        elif it is not None and s.startswith("student"):
            for k, p in COMBINE.items():
                if m := re.search(p, s):
                    out.setdefault(f"student/{k}", []).append((it, float(m[1])))
        elif it is not None and (m := re.match(r"((?:Episode_Reward|Curriculum|Metrics)/[\w/]+): (-?[\d.]+(?:e-?\d+)?)$", s)):
            out.setdefault(m[1], []).append((it, float(m[2])))
    return {k: tuple(np.array(v).T) for k, v in out.items()}


def goals(data):
    return {k: sign for k in data for p, sign in GOALS.items() if re.fullmatch(p, k)}


def judge(data, now, patience=300, final_stage=0):
    """-> (verdict, {metric: (state, before, last)}) using nothing after iteration `now`."""
    start = min(x[0][0] for x in data.values())
    if now - start < 2 * patience:
        return "EARLY", {}
    res = {}
    for k, sign in goals(data).items():
        x, y = data[k]
        a, b = y[(x > now - patience) & (x <= now)], y[(x > now - 2 * patience) & (x <= now - patience)]
        if len(a) < 4 or len(b) < 4:
            continue
        seen = y[x <= now]
        w = max(1, len(seen) // 40)
        smooth = np.convolve(seen, np.ones(w) / w, "valid")
        noise = 2 * np.sqrt(a.var() / len(a) + b.var() / len(b))
        step = max(0.03 * np.ptp(smooth), noise, 1e-4)
        gain = sign * (a.mean() - b.mean())
        res[k] = ("gaining" if gain > step else "dropping" if gain < -step else "flat", b.mean(), a.mean())
    states = {s for s, _, _ in res.values()}
    moved = [k for k, (x, y) in data.items() if k.startswith("Curriculum/") and "/rise/" not in k and "/terrain_levels/" not in k
             and len(w := y[(x > now - patience) & (x <= now)]) and np.ptp(w) > 1e-9]
    if not res:
        return "NO GOAL METRICS", res
    level = res.get("Curriculum/terrain_levels/mean")
    if level and level[2] < 0.3:   # robots start on levels 0-2: a mean near 0 means the levelling rule demotes them all
        return "WORSE (terrain stuck at the easiest level)", res
    if "gaining" in states:
        return "IMPROVING", res
    if moved or now < final_stage:
        return "CURRICULUM", res
    return ("WORSE" if "dropping" in states else "FLAT"), res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--final-stage", type=int, default=0, help="iteration of the last curriculum stage")
    a = ap.parse_args()
    with open(a.log, errors="replace") as f:
        data = parse(f)
    now = int(max(x[0][-1] for x in data.values()))
    patience = a.patience or (300 if any(k.startswith("student/") for k in data) else 500)
    verdict, res = judge(data, now, patience, a.final_stage)
    for k, (s, b, v) in res.items():
        print(f"  {s:8s} {k}: {b:.4g} -> {v:.4g}")
    print(f"{verdict} at iteration {now}")


if __name__ == "__main__":
    main()
