#!/usr/bin/env python3
"""Full fine-tune of a small chat model on gen_data.py output (loss on the program only).

    python train_sft.py --model Qwen/Qwen2.5-0.5B-Instruct --data train.jsonl --out ckpt/qwen05-sft

The tuned model is prompted with the SHORT system prompt below (no few-shot examples), which is what
makes it cheap to prefill on the robot; planner.SFT_SYSTEM must stay identical to it.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from planner import SFT_SYSTEM, user_message  # noqa: E402


def build(tok, ex, model_id):
    msgs = [{"role": "system", "content": SFT_SYSTEM},
            {"role": "user", "content": user_message(ex["scene"], ex["cmd"], ex.get("previous"))}]
    kw = {"enable_thinking": False} if "qwen3" in model_id.lower() else {}
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    eos = tok.eos_token or ""
    end = {"qwen": "<|im_end|>"}.get("qwen" if "<|im_end|>" in prompt else "", eos)
    a_ids = tok(ex["program"] + end, add_special_tokens=False).input_ids
    return p_ids + a_ids, [-100] * len(p_ids) + a_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many steps (smoke test)")
    ap.add_argument("--val", type=int, default=200, help="hold out this many examples to report a validation loss")
    a = ap.parse_args()
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    cfg = AutoConfig.from_pretrained(a.model)
    if hasattr(cfg, "vision_config"):     # Qwen3.5 is an image-text model: train it whole-format, so the saved model
        from transformers import AutoModelForImageTextToText as Auto      # converts to GGUF like the original; text only
    else:
        Auto = AutoModelForCausalLM
    # fp32 weights and optimizer, bf16 compute: updates of lr 1e-5 vanish in bf16 weights
    model = Auto.from_pretrained(a.model, dtype=torch.float32)
    for n, p in model.named_parameters():
        if "visual" in n or "vision" in n:
            p.requires_grad_(False)
    model.to(dev).train()
    print(f"{type(model).__name__}: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.0f}M trained parameters",
          flush=True)
    data = [build(tok, json.loads(l), a.model) for l in open(a.data) if l.strip()]
    random.Random(1).shuffle(data)
    val, data = data[:a.val], data[a.val:]
    print(f"{len(data)} examples (+{len(val)} validation), mean {sum(len(d[0]) for d in data) / len(data):.0f} tokens, "
          f"device {dev}", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = int(math.ceil(len(data) / a.bs) * a.epochs)
    if a.max_steps:
        steps = min(steps, a.max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * max(0.0, 1 - s / steps))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def tensors(batch):
        L = max(len(x) for x, _ in batch)
        ids = torch.tensor([x + [pad] * (L - len(x)) for x, _ in batch], device=dev)
        lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in batch], device=dev)
        att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in batch], device=dev)
        return ids, att, lab

    def loss_of(batch):
        ids, att, lab = tensors(batch)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            return model(input_ids=ids, attention_mask=att, labels=lab).loss

    @torch.no_grad()
    def val_loss():
        model.eval()
        ls = [loss_of(val[i:i + a.bs]).item() for i in range(0, len(val), a.bs)]
        model.train()
        return sum(ls) / max(len(ls), 1)
    rng, step, t0 = random.Random(a.seed), 0, time.time()
    while step < steps:
        order = list(range(len(data)))
        rng.shuffle(order)
        for i in range(0, len(order), a.bs):
            if step >= steps:
                break
            loss = loss_of([data[j] for j in order[i:i + a.bs]])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if step % 25 == 0 or step < 6:
                print(f"step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
            if step % 200 == 0 and val:
                print(f"step {step} validation loss {val_loss():.4f}", flush=True)
            step += 1
    if val:
        print(f"final validation loss {val_loss():.4f}", flush=True)
    model.to(torch.bfloat16).save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
