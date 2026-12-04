#!/usr/bin/env python3
"""score_ifbench.py - score a gen.py IFBench output with AllenAI's own checker (2026-12-04).

PREREG.md: IFBench, strict scoring, on the final answer (the thinking is removed, as AllenAI's README does for
thinking models). Needs `pip install ifbench`. Writes per-prompt results back as gen-style rows with "correct" set, so
score.py can bootstrap it like the other benchmarks, and prints strict and loose prompt-level accuracy.

usage: score_ifbench.py <gen_ifbench.jsonl> <test_ifbench.jsonl> <out_scored.jsonl>
"""
import ast
import json
import sys


def main():
    gen_path, data_path, out_path = sys.argv[1:4]
    try:
        from ifbench import evaluation_lib as ev
    except ImportError:  # 2026-12-04: the installed package has the checkers but not evaluation_lib; it sits at the
        import evaluation_lib as ev  # root of the allenai/IFBench source tree (run with PYTHONPATH pointing there)
    data = {}
    for line in open(data_path, encoding="utf-8"):
        r = json.loads(line)
        ids = r["instruction_id_list"]
        ids = ast.literal_eval(ids) if isinstance(ids, str) else ids
        kw = r["kwargs"]
        kw = ast.literal_eval(kw) if isinstance(kw, str) and not kw.lstrip().startswith("[{\"") else (
            json.loads(kw) if isinstance(kw, str) else kw)
        # The dataset stores counts as 3.0; the checkers index lists with them, so whole floats become ints.
        kw = [{k: (int(v) if isinstance(v, float) and v.is_integer() else v) for k, v in d.items() if v is not None}
              for d in kw]
        data[r["id"]] = ev.InputExample(key=int(r["id"].split("-")[1]), instruction_id_list=list(ids),
                                        prompt=r["prompt"], kwargs=kw)
    rows = [json.loads(line) for line in open(gen_path, encoding="utf-8")]
    strict = loose = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            inp = data[r["id"]]
            final = r["text"].split("\n</think>\n", 1)[1] if "\n</think>\n" in r["text"] else ""
            resp = {inp.prompt: final}
            s = ev.test_instruction_following_strict(inp, resp).follow_all_instructions if r["finished"] else False
            lo = ev.test_instruction_following_loose(inp, resp).follow_all_instructions if r["finished"] else False
            strict += s
            loose += lo
            f.write(json.dumps({**{k: v for k, v in r.items() if k != "text"}, "correct": bool(s),
                                "correct_loose": bool(lo)}) + "\n")
    print(f"IFBench prompt-level accuracy: strict {strict / len(rows):.3f}, loose {loose / len(rows):.3f} "
          f"over {len(rows)} prompts -> {out_path}")


if __name__ == "__main__":
    main()
