#!/usr/bin/env python3
"""sft.py - release 2: teach Qwen4 its own shortest correct answers, with a LoRA adapter (2026-12-04, exploratory).

Runs on one B300 in /root/tvenv (Transformers main, PEFT). Each example is a high-effort conversation whose assistant
turn is the model's own shortest correct answer (select_shortest.py). Loss only on the assistant turn. LoRA on the
attention projections (full and linear attention) and the shared expert; the 256 routed experts are left alone.
Plain loop, no Trainer: one sequence per micro-step, gradient accumulation, gradient checkpointing, BF16.

usage: sft.py --model DIR --pool data/train_pool.jsonl --sel sft_select.jsonl --out DIR
              [--rank 32] [--lr 1e-4] [--accum 16] [--max-len 8192] [--epochs 1] [--limit N]
"""
import argparse
import json
import math
import os
import random
import time

import torch

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
           "shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj"]


def build_examples(tok, pool, sel, max_len):
    prompts = {r["id"]: r["prompt"] for r in pool}
    out, skipped = [], 0
    for s in sel:
        user = [{"role": "user", "content": prompts[s["id"]]}]
        full = user + [{"role": "assistant", "content": s["final"].strip(), "reasoning_content": s["think"].strip()}]
        p_ids = tok.apply_chat_template(user, add_generation_prompt=True, tokenize=True, reasoning_effort="high")
        f_ids = tok.apply_chat_template(full, tokenize=True, reasoning_effort="high")
        p_ids = p_ids["input_ids"] if isinstance(p_ids, dict) else list(p_ids)
        f_ids = f_ids["input_ids"] if isinstance(f_ids, dict) else list(f_ids)
        if f_ids[:len(p_ids)] != p_ids:
            raise SystemExit(f"chat template prefix mismatch on {s['id']}: the training text would not match generation")
        if len(f_ids) > max_len:
            skipped += 1
            continue
        out.append((f_ids, len(p_ids)))
    return out, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--sel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    pool = [json.loads(line) for line in open(a.pool, encoding="utf-8")]
    sel = [json.loads(line) for line in open(a.sel, encoding="utf-8")]
    ex, skipped = build_examples(tok, pool, sel, a.max_len)
    random.Random(0).shuffle(ex)
    if a.limit:
        ex = ex[:a.limit]
    n_tok = sum(len(f) - p for f, p in ex)
    print(f"{len(ex)} examples ({skipped} over {a.max_len} tokens skipped), {n_tok:,} answer tokens", flush=True)

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, bias="none",
                     target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
                                    r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|"
                                    r"mlp\.shared_expert\.(gate_proj|up_proj|down_proj))")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    print(f"model ready in {time.time() - t0:.0f} s", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    steps = math.ceil(len(ex) * a.epochs / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, steps // 10)) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    model.train()
    step, micro, run_loss, run_tok = 0, 0, 0.0, 0
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    for epoch in range(a.epochs):
        for f_ids, p_len in ex:
            ids = torch.tensor([f_ids], device="cuda")
            labels = ids.clone()
            labels[:, :p_len] = -100
            out = model(input_ids=ids, labels=labels)
            n = int((labels != -100).sum()) - 1
            (out.loss * n / 4096 / a.accum).backward()  # token-weighted, scaled to a typical micro-batch
            run_loss += float(out.loss) * n
            run_tok += n
            micro += 1
            if micro % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                rec = {"step": step, "of": steps, "loss": run_loss / max(run_tok, 1), "lr": sched.get_last_lr()[0],
                       "elapsed_s": round(time.time() - t0)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(rec, flush=True)
                run_loss, run_tok = 0.0, 0
                if step % 50 == 0:
                    model.save_pretrained(os.path.join(a.out, f"step{step}"))
    model.save_pretrained(os.path.join(a.out, "final"))
    print(f"saved {a.out}/final after {step} steps, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
