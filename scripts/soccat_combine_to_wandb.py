"""Send a combine run's printed metrics to W&B; safe to repeat, only new iterations are added.
    WANDB_API_KEY=... python scripts/soccat_combine_to_wandb.py <run name> <slurm log> [--done]"""
import re
import sys

import wandb

PROJECT = dict(entity="microsoccat", project="soccat")
QUIET = dict(console="off", disable_git=True, disable_code=True, x_disable_meta=True, x_disable_stats=True, silent=True)
F = r"([\d.]+)"
HEAD = [(r"^it \d+ bc_rmse " + F + " rad", ["loss/bc_rmse"]),
        (r"bc_rmse walk/sit " + F + " get-up " + F, ["loss/bc_rmse_walk_sit", "loss/bc_rmse_getup"])]
ROW = [(r"get-up lying " + F + r"% of (\d+) after falls " + F + r"% of (\d+) in " + F,
        ["getup_lying_pct", "getup_lying_n", "getup_after_fall_pct", "getup_after_fall_n", "getup_time_s"]),
       (r"walk " + F + " sit " + F, ["falls_per_min_walk", "falls_per_min_sit"]), (r"rise " + F, ["falls_per_min_rise"]),
       (r"sitting " + F + "% up again " + F + "%", ["sitting_pct", "up_again_pct"]), (r"speed error " + F, ["speed_error"]),
       (r"backwards (-?[\d.]+)% of", ["backward_pct"]),
       (r"pushing at (-?[\d.]+) m/s, stuck " + F + "%", ["push_speed", "push_stuck_pct"])]
EMPTY = {"getup_lying_pct": "getup_lying_n", "getup_after_fall_pct": "getup_after_fall_n"}


def parse(path):
    rows = {}
    it = None
    for line in open(path, errors="replace"):
        if m := re.match(r"it (\d+) bc_rmse", line):
            it = int(m[1])
            rows[it] = {k: float(v) for p, ks in HEAD if (h := re.search(p, line)) for k, v in zip(ks, h.groups())}
        elif it and (m := re.match(r"\s+(student|control)\s", line)):
            for p, ks in ROW:
                if h := re.search(p, line):
                    got = dict(zip(ks, map(float, h.groups())))
                    rows[it].update({f"{m[1]}/{k}": v for k, v in got.items() if got.get(EMPTY.get(k), 1) > 0})
    return rows


if __name__ == "__main__":
    name, log = sys.argv[1:3]
    rows = parse(log)
    run = wandb.init(**PROJECT, id=name, name=name, resume="allow", job_type="distill", tags=["v1.5", "distill"],
                     config={"method": "DAgger", "control": "the separate teacher policies, in the same envs"},
                     settings=wandb.Settings(**QUIET))
    last = run.step if run.resumed else 0
    new = [i for i in sorted(rows) if i >= last]
    for i in new:
        run.log(rows[i], step=i)
    run.finish()
    print(name, "sent", len(new), "points, up to iteration", max(rows, default=0))
