#!/usr/bin/env python3
"""gen.py - run Qwen4 on a problem file with vLLM and record thinking length and correctness (2026-12-04).

Runs on the GPU box. One output row per (item, seed): thinking tokens (generated ids before </think>), total tokens,
whether it finished, the extracted answer, correct or not, and the full text. Grading rules are the ones in
PREREG.md. With --edit, the weight edit in that .pt file is applied through vLLM's own load_weights before generating
(edit.py writes those files), so a sweep never reloads the 114 GB checkpoint.

usage: gen.py --model DIR --data FILE[,FILE] --effort high --seeds 1 --max-tokens 32768 --out FILE
              [--limit N] [--edit FILE.pt] [--tag NAME]
"""
import argparse
import json
import os
import re
import sys
import time


def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k].strip()
        k += 1
    return None


def norm_math(s):
    s = s.replace("\\!", "").replace("\\,", "").replace("\\left", "").replace("\\right", "").replace(" ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    return s.strip("$.").rstrip(".")


def grade_math(pred, gold):
    if pred is None:
        return False
    if re.fullmatch(r"-?\d+", gold.strip()):
        m = re.fullmatch(r"\s*0*(-?\d+)\s*", norm_math(pred))
        return bool(m) and int(m.group(1)) == int(gold)
    try:
        from math_verify import parse, verify
        return bool(verify(parse("$" + gold + "$"), parse("$" + pred + "$")))
    except Exception:  # noqa: BLE001 - math_verify missing or failed: fall back to normalized string match
        return norm_math(pred) == norm_math(gold)


def grade_mcq(final, gold, letters):
    m = re.findall(rf"ANSWER:\s*\**\(?([{letters}])\)?", final)
    if m:
        pred = m[-1]
    else:
        m = re.findall(rf"(?<![A-Za-z])([{letters}])(?![A-Za-z])", final)
        pred = m[-1] if m else None
    return pred, pred == gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--edit", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--keep-text", action="store_true", default=True)
    a = ap.parse_args()

    rows = []
    for path in a.data.split(","):
        with open(path, encoding="utf-8") as f:
            part = [json.loads(line) for line in f if line.strip()]
        rows += part[:a.limit] if a.limit else part
    jobs = [(r, s) for r in rows for s in range(a.seed_offset, a.seed_offset + a.seeds)]
    print(f"{len(rows)} items x {a.seeds} seeds = {len(jobs)} generations, effort {a.effort}", flush=True)

    from vllm import LLM, SamplingParams
    kw = dict(model=a.model, trust_remote_code=True, gpu_memory_utilization=a.gpu_mem,
              max_model_len=a.max_tokens + 4096, enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 0, "video": 0})
    if not a.no_mtp:
        kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": 3}
    if a.edit:
        kw["worker_extension_cls"] = "edit_ext.EditExt"
        # vLLM's in-place reload wants room beside the KV cache (it asked for 38 GiB for the largest layer and found
        # 33 at 0.90, 2026-12-04). Outputs do not depend on how much of the card the cache gets.
        kw["gpu_memory_utilization"] = min(a.gpu_mem, 0.75)
    t0 = time.time()
    llm = LLM(**kw)
    print(f"model loaded in {time.time() - t0:.0f} s", flush=True)
    if a.edit:
        r = llm.collective_rpc("apply_edit_file", args=(os.path.abspath(a.edit),))
        print("edit applied:", r, flush=True)
    tok = llm.get_tokenizer()
    end_think = tok.convert_tokens_to_ids("</think>")
    assert isinstance(end_think, int) and end_think >= 0, f"no </think> token id: {end_think}"

    convs = [[{"role": "user", "content": r["prompt"]}] for r, _ in jobs]
    params = [SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, max_tokens=a.max_tokens, seed=s)
              for _, s in jobs]
    t1 = time.time()
    outs = llm.chat(convs, params, chat_template_kwargs={"reasoning_effort": a.effort}, use_tqdm=True)
    gen_s = time.time() - t1

    n_tok = 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for (r, s), o in zip(jobs, outs):
            c = o.outputs[0]
            ids = list(c.token_ids)
            n_tok += len(ids)
            k = ids.index(end_think) if end_think in ids else -1
            n_think = k if k >= 0 else len(ids)
            # </think> is a special token, so vLLM strips it from c.text (found 2026-12-04: every answer graded
            # wrong). Split on the token ids instead and decode each part.
            think_text = tok.decode(ids[:k] if k >= 0 else ids, skip_special_tokens=True)
            final = tok.decode(ids[k + 1:], skip_special_tokens=True) if k >= 0 else ""
            text = think_text + "\n</think>\n" + final
            finished = c.finish_reason == "stop" and k >= 0
            row = {"id": r["id"], "bench": r["bench"], "seed": s, "effort": a.effort, "tag": a.tag,
                   "n_think": n_think, "n_total": len(ids), "finished": finished, "finish_reason": c.finish_reason}
            if r["kind"] == "math":
                pred = last_boxed(final) if finished else None
                row.update(pred=pred, gold=r["answer"], correct=finished and grade_math(pred, r["answer"]))
            elif r["kind"] == "mcq":
                pred, ok = grade_mcq(final, r["answer"], r["letters"]) if finished else (None, False)
                row.update(pred=pred, gold=r["answer"], correct=ok)
            row["text"] = text
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"generated {n_tok:,} tokens in {gen_s:.0f} s ({n_tok / max(gen_s, 1):,.0f} tok/s) -> {a.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
