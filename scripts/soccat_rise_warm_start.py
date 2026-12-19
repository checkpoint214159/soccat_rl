"""Make a Rise model_0.pt from a StandUp-V15 checkpoint: actor and normalizers kept, action noise reset, fresh critic.

The critic is re-initialised from --template (the rewards differ); counters start at 0, so no MICRODUCK_WARM_START.
    python scripts/soccat_rise_warm_start.py --src <standup model.pt> --template <rise model_0.pt> --out <run dir>/model_0.pt
"""
import argparse

import torch

ap = argparse.ArgumentParser()
for k in ("src", "template", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--std", type=float, default=0.5)
a = ap.parse_args()
src, ck = (torch.load(p, map_location="cpu", weights_only=False) for p in (a.src, a.template))
old, new = src["actor_state_dict"], ck["actor_state_dict"]
assert {k: v.shape for k, v in old.items()} == {k: v.shape for k, v in new.items()}
ck["actor_state_dict"] = {k: v.clone() for k, v in old.items()}
ck["actor_state_dict"]["distribution.std_param"].fill_(a.std)
ck["actor_state_dict"]["obs_normalizer.count"].fill_(1_000_000)   # let it adapt to the new starts
ck["optimizer_state_dict"]["state"] = {}
ck["iter"] = 0
env_state = (ck.get("infos") or {}).get("env_state")
assert env_state is not None and "common_step_counter" in env_state, ck.get("infos")
env_state["common_step_counter"] = 0
torch.save(ck, a.out)
print("wrote", a.out, "| std", a.std, "| from iter", src["iter"])
