#!/usr/bin/env python3
"""upload_tldr.py - publish one release (weights repo and GGUF repo) to the lowattnspan org (2026-12-04).

Order matters: the honest model card and NOTICE go up first, while the repo is still private, and only then is the
repo made public and the big files uploaded (private storage is capped at 100 GB, the weights are 114 GB). So the
public repo never exists without the card that says the model failed its pre-registered rule. Old files in the repo
(the GGUF repo held the first failed model's quants) are deleted in the same first commit.

HF_TOKEN comes from the environment (dt.py hfbg); it is never printed or written.

usage: upload_tldr.py <repo_name> <card.md> <notice> <weights_dir> <gguf_dir>
"""
import os
import shutil
import sys

from huggingface_hub import HfApi

ORG = "lowattnspan"


def keep(f):
    """The full-precision GGUF of the language model (113 GB) duplicates the safetensors repo and is not uploaded."""
    return not f.endswith("-BF16.gguf") or f.startswith("mmproj-")


def main():
    name, card, notice, wdir, gdir = sys.argv[1:6]
    api = HfApi(token=os.environ["HF_TOKEN"])
    up = getattr(api, "upload_large_folder", None) or api.upload_folder  # 2.x dropped the separate large-folder call
    for repo, folder, kind in ((f"{ORG}/{name}", wdir, "weights"), (f"{ORG}/{name}-GGUF", gdir, "gguf")):
        files = api.list_repo_files(repo)
        stale = [f for f in files if f not in (".gitattributes",)]
        text = open(card, encoding="utf-8").read()
        if kind == "gguf":
            listing = "\n".join(f"| `{f}` | {os.path.getsize(os.path.join(folder, f)) / 2**30:.1f} GB |"
                                for f in sorted(os.listdir(folder)) if f.endswith(".gguf") and keep(f))
            text = text.replace("library_name: transformers\n", "library_name: gguf\n", 1)
            head, body = text.split("\n# ", 1)
            title, rest = body.split("\n", 1)
            text = (f"{head}\n# {title}-GGUF\n\nGGUF files of [{ORG}/{name}](https://huggingface.co/{ORG}/{name}) for "
                    f"llama.cpp (converted with release b12992). The quantized files were not benchmarked "
                    f"separately; every number below was measured on the BF16 weights in vLLM.\n\n| File | Size |\n"
                    f"|---|---|\n{listing}\n\n`mtp-*` is the multi-token-prediction draft head and `mmproj-*` the "
                    f"vision projector, both unchanged from the base model.\n{rest}")
        with open(os.path.join(folder, "README.md"), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        shutil.copy(notice, os.path.join(folder, "NOTICE"))
        if not os.path.exists(os.path.join(folder, "LICENSE")):
            shutil.copy(os.path.join(wdir, "LICENSE"), os.path.join(folder, "LICENSE"))
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        ops = [CommitOperationDelete(path_in_repo=f) for f in stale]
        ops += [CommitOperationAdd(path_in_repo=n, path_or_fileobj=os.path.join(folder, n))
                for n in ("README.md", "NOTICE", "LICENSE")]
        api.create_commit(repo, ops, commit_message="Model card, NOTICE and LICENSE; remove files of an earlier model")
        print(f"{repo}: card up, {len(stale)} old files removed", flush=True)
        try:
            api.update_repo_settings(repo, private=False)
        except AttributeError:  # older huggingface_hub
            api.update_repo_visibility(repo, private=False)
        print(f"{repo}: public", flush=True)
        if kind == "weights":
            up(repo_id=repo, folder_path=folder, repo_type="model",
                                    ignore_patterns=["*.pt", "MERGE_SUMMARY.json"])
        else:
            up(repo_id=repo, folder_path=folder, repo_type="model",
                                    allow_patterns=["*Q4_K_M.gguf", "*Q8_0.gguf", "mmproj-*.gguf", "SHA256SUMS",
                                                    "README.md", "NOTICE", "LICENSE"])
        got = set(api.list_repo_files(repo))
        want = {f for f in os.listdir(folder) if f.endswith((".safetensors", ".gguf")) and keep(f)}
        missing = sorted(want - got)
        print(f"{repo}: {len(got)} files on the hub, missing {missing}", flush=True)
        if missing:
            sys.exit(f"UPLOAD INCOMPLETE {repo}")
    print(f"PUBLISHED {name}")


if __name__ == "__main__":
    main()
