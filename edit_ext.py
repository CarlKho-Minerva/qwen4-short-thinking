"""edit_ext.py - a vLLM worker extension that swaps rank-k residual-writer edits into a running Qwen4 (2026-12-04).

Loaded with LLM(..., worker_extension_cls="edit_ext.EditExt") and called through llm.collective_rpc. It never trusts a
partial reload: every call reloads ALL tensors of every decoder layer (except the PLE n-gram table, which no edit
touches), recomputed from the original safetensors on disk, so the previous edit is always fully undone and vLLM's own
post-load processing (FlashInfer's expert layout, the fused shared expert) runs on complete modules.

Edit math, per residual writer W (output axis = the 2048-wide hidden axis), applied in the spec's order:
    W' = W - s * B B^T W        B: [2048, k] with orthonormal columns, s: strength
This is OpenUncensored's form; s = 1 removes the B directions from what the layer writes, s > 1 overshoots.

Spec (torch.save'd dict):
    {"components": [{"name": str, "per_tensor": {tensor_name: (B, s)}}             # e.g. OpenUncensored's file
                    | {"name": str, "B": Tensor[2048, k], "s": float, "tensors": [tensor_names]}],
     "note": str}
An empty component list restores the original weights.
"""
import json
import os
import time

import torch

HIDDEN = 2048


def _hidden_axis(shape):
    if len(shape) == 2:
        assert shape[0] == HIDDEN, f"2-D writer {shape} does not lead with hidden={HIDDEN}"
        return 0
    axes = [i for i, d in enumerate(shape) if d == HIDDEN]
    assert len(axes) == 1, f"ambiguous hidden axis in {shape}"
    return axes[0]


def apply_rank_k(W, B, s):
    """W' = W - s B B^T W along W's hidden axis, in fp32 on W's device, returned in W's dtype."""
    ax = _hidden_axis(tuple(W.shape))
    Wm = W.float().movedim(ax, -1)
    Bf = B.to(Wm.device, torch.float32)
    upd = (Wm @ Bf) @ Bf.T
    return (Wm - float(s) * upd).movedim(-1, ax).to(W.dtype)


class EditExt:
    _orig_index = None

    def _index(self):
        if EditExt._orig_index is None:
            model_dir = self.vllm_config.model_config.model
            with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
                wm = json.load(f)["weight_map"]
            EditExt._orig_index = (model_dir, wm)
        return EditExt._orig_index

    _lora_cache = {}

    def _lora(self, adapter_dir):
        """name -> (A, B, alpha / r) for one PEFT adapter directory, read once."""
        if adapter_dir not in EditExt._lora_cache:
            import re
            from safetensors.torch import load_file
            cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
            sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
            pairs = {}
            for k, v in sd.items():
                m = re.match(r"(?:base_model\.model\.)?(.*)\.lora_([AB])\.weight$", k)
                if m:
                    pairs.setdefault(m.group(1) + ".weight", {})[m.group(2)] = v
            EditExt._lora_cache[adapter_dir] = {n: (p["A"], p["B"], cfg["lora_alpha"] / cfg["r"])
                                                for n, p in pairs.items()}
        return EditExt._lora_cache[adapter_dir]

    def _layer_tensors(self):
        _, wm = self._index()
        return sorted(n for n in wm if n.startswith("model.language_model.layers.") and ".ple." not in n)

    def _weights(self, spec):
        from safetensors import safe_open
        model_dir, wm = self._index()
        comps = spec.get("components", [])
        by_shard = {}
        names = self._layer_tensors()
        # 2026-12-04: a "rows" component scales chosen rows of the output head (the tokens that open a re-check),
        # the weight-only cousin of penalising those tokens in training. The head is reloaded only when one is used
        # or was used before, so a later spec without it restores the original rows.
        if any("rows" in c for c in comps) or getattr(EditExt, "_head_touched", False):
            names = names + ["lm_head.weight"]
            EditExt._head_touched = True
        for n in names:
            by_shard.setdefault(wm[n], []).append(n)
        dev = torch.device("cuda", torch.cuda.current_device())
        self._edited = 0
        for shard, names in sorted(by_shard.items()):
            with safe_open(os.path.join(model_dir, shard), framework="pt", device="cpu") as f:
                for n in names:
                    W = f.get_tensor(n)
                    touched = False
                    for c in comps:
                        if "rows" in c:
                            if n == c["rows"]["tensor"]:
                                W = W.clone()
                                idx = torch.as_tensor(c["rows"]["ids"], dtype=torch.long)
                                W[idx] = (W[idx].float() * float(c["rows"]["scale"])).to(W.dtype)
                                touched = True
                            continue
                        if "lora_path" in c:
                            # 2026-12-04: a LoRA adapter from sft.py added at a chosen scale, so adapter strength and
                            # blends of adapters can be swept without writing a merged checkpoint each time.
                            pair = self._lora(c["lora_path"]).get(n)
                            if pair is not None:
                                A, Bm, base_scale = pair
                                W = (W.to(dev).float() + float(c["scale"]) * base_scale
                                     * (Bm.to(dev).float() @ A.to(dev).float())).to(W.dtype)
                                touched = True
                            continue
                        if "per_tensor" in c:
                            if n in c["per_tensor"]:
                                B, s = c["per_tensor"][n]
                                W = apply_rank_k(W.to(dev), B, s)
                                touched = True
                        elif n in c["tensors"]:
                            W = apply_rank_k(W.to(dev), c["B"], c["s"])
                            touched = True
                    self._edited += touched
                    yield n, W

    # ---- activation capture (needs enforce_eager=True and prefix caching off, one sequence per forward) ----
    def install_capture(self):
        """Hook every decoder layer. After layer L the four HC streams hold `hs + inj * mlp_out` (vLLM defers that
        combine into layer L+1); we store the stream SUM of it, the space a residual-writer edit acts on."""
        model = self.model_runner.get_model()
        layers = [m for _, m in model.named_modules() if type(m).__name__ == "Qwen4ExpDecoderLayer"]
        layers.sort(key=lambda m: m.layer_idx)
        self._cap = {"want_T": -1, "pos": None, "out": {}, "shapes": None}
        self._cap_handles = []

        def make_hook(idx):
            def hook(mod, inp, out):
                c = self._cap
                hs, mlp_out, inj = out
                if not torch.is_tensor(mlp_out):
                    # vLLM's GatedSharedMoEOutput (2026-12-04): the block output is routed + sigmoid(gate) * shared,
                    # combined lazily inside the next layer's fused kernel.
                    mlp_out = mlp_out.routed + torch.sigmoid(mlp_out.shared_gate.float()).to(mlp_out.shared.dtype) \
                        * mlp_out.shared
                T = mlp_out.shape[0]
                if T != c["want_T"] or c["pos"] is None:
                    return
                if c["shapes"] is None:
                    c["shapes"] = (tuple(hs.shape), tuple(mlp_out.shape), tuple(inj.shape))
                p = c["pos"]
                h = hs[p].float().view(len(p), -1, HIDDEN)
                full = h + inj[p].float().view(len(p), -1, 1) * mlp_out[p].float().view(len(p), 1, HIDDEN)
                c["out"][idx] = full.sum(1).half().cpu()
            return hook

        for m in layers:
            self._cap_handles.append(m.register_forward_hook(make_hook(m.layer_idx)))
        return {"hooked_layers": len(layers)}

    def set_capture(self, T, positions):
        self._cap["want_T"] = int(T)
        self._cap["pos"] = torch.as_tensor(positions, dtype=torch.long, device="cuda")
        self._cap["out"] = {}
        return True

    def get_capture(self):
        c = self._cap
        if not c["out"]:
            return {"ok": False, "shapes": c["shapes"]}
        L = sorted(c["out"])
        x = torch.stack([c["out"][i] for i in L], dim=1)  # [n_pos, n_layers, 2048]
        c["out"], c["pos"], c["want_T"] = {}, None, -1
        # vLLM's RPC serializer mangles tensors (lists, then strings; 2026-12-04), so hand back a file path instead.
        c["n"] = c.get("n", 0) + 1
        path = f"/root/w/out/cap_tmp/{os.getpid()}_{c['n']}.pt"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(x, path)
        return {"ok": True, "layers": L, "path": path, "shapes": c["shapes"]}

    def apply_edit_file(self, path):
        spec = torch.load(path, map_location="cpu", weights_only=False)
        return self.apply_edit_spec(spec)

    def apply_edit_spec(self, spec):
        t0 = time.time()
        self.reload_weights(weights_iterator=self._weights(spec), is_checkpoint_format=True)
        torch.cuda.synchronize()
        return {"edited_tensors": self._edited, "components": [c["name"] for c in spec.get("components", [])],
                "seconds": round(time.time() - t0, 1)}
