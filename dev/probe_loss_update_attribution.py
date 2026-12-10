#!/usr/bin/env python3
"""G1: per-loss parameter gradients on fixed real batches.

Usage:
  python dev/probe_loss_update_attribution.py CKPT MANIFEST --output out.json

Read-only with respect to model/optimizer state and checkpoints. One forward
graph is retained while each actual weighted contribution is differentiated for
representative frontend/core parameters. Full-trainable-param gradient norms are
computed only for selected losses to bound representative-layer bias.

The saved optimizer state is Adafactor second-moment history, not a per-loss
update decomposition. This script therefore does NOT claim historical Adam
update attribution. It reports gradient norms, pairwise cosines, negative
gradient vs total-gradient cosine, and parameter-group totals on the replayed
batch. A separate counterfactual update can be obtained by stepping a cloned
optimizer after supplying a chosen gradient, but is intentionally not done here.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.ckpt import build_model, load_blob, step_of  # noqa: E402
from model.config import MJEPAConfig  # noqa: E402
from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from training.losses import maybe_autocast  # noqa: E402
from training.train import make_optimizer, build_optimizer  # noqa: E402
from copy import deepcopy  # noqa: E402


def _cos(a, b, eps=1e-12):
    if a is None or b is None or a.numel() == 0 or b.numel() == 0:
        return None
    na, nb = float(a.norm()), float(b.norm())
    if na <= eps or nb <= eps:
        return None
    return float(torch.dot(a, b) / (na * nb))


def _param_map(raw):
    out = {}
    for modname in ("image_online", "text_online"):
        enc = getattr(raw, modname)
        if getattr(enc.frontend, "blocks", None):
            out[f"{modname}.frontend.last"] = enc.frontend.blocks[-1].mlp[-1].weight
        core = getattr(enc, "core", None)
        if core is not None and getattr(core, "blocks", None):
            out[f"{modname}.core.last"] = core.blocks[-1].mlp[-1].weight
    shared = getattr(raw, "shared_online", None)
    if shared is not None and getattr(shared, "blocks", None):
        out["shared.core.last"] = shared.blocks[-1].mlp[-1].weight
    return out


def _param_groups(raw):
    """Trainable parameter groups with shared-parameter IDs deduplicated."""
    names, seen = [], set()
    for name, p in raw.named_parameters():
        if id(p) in seen or not p.requires_grad:
            continue
        seen.add(id(p))
        names.append((name, p))

    def select(predicate):
        return [(name, p) for name, p in names if predicate(name)]

    groups = {
        "shared_core": select(lambda n: n.startswith("shared_online.") or
                              (".core." in n and not n.startswith(("image_online", "text_online")))),
        "image_input_frontend": select(lambda n: n.startswith((
            "image_online.patch_embed.", "image_online.frontend.",
            "image_online.embedding.", "image_online.embed_proj.", "image_online.pos_embed"))),
        "text_input_frontend": select(lambda n: n.startswith((
            "text_online.patch_embed.", "text_online.frontend.",
            "text_online.embedding.", "text_online.embed_proj.", "text_online.pos_embed"))),
        "image_head": select(lambda n: n.startswith("image_online.head.")),
        "text_head": select(lambda n: n.startswith("text_online.head.")),
        "txt_from_img_reader": select(lambda n: n.startswith("txt_from_img.")),
        "text_decoder": select(lambda n: n.startswith("text_decoder.")),
    }
    return groups


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--step", type=int, default=30)
    ap.add_argument("--total-steps", type=int, default=100)
    ap.add_argument("--full-norm-losses", default="token_center_anchor,recon,jepa")
    ap.add_argument("--optim", default="adamw8bit")
    ap.add_argument("--update-losses", default="token_center_anchor,recon,cross,jepa,psi_h_var")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="in-memory cfg override for counterfactual replay; repeatable")
    ap.add_argument("--training-loss-mode", action="store_true",
                    help="use model.train() and reset step buffers per sample; needed "
                         "for current-microbatch grouped within-PR/energy losses. No "
                         "optimizer step or EMA commit is performed")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA；模型按 bf16 加载，梯度统计转 fp32")

    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=False)
    for item in a.set:
        if "=" not in item:
            raise SystemExit(f"--set 需要 KEY=VALUE: {item}")
        key, raw_value = item.split("=", 1)
        # config_from_checkpoint 会为旧 ckpt 补默认值；这里再允许当前 dataclass
        # 已知但旧 cfg 恢复后仍可能缺席的字段，不能把“旧档案没有该键”误判为未知。
        if key not in MJEPAConfig.__dataclass_fields__:
            raise SystemExit(f"unknown cfg key: {key}")
        current = getattr(cfg, key, getattr(MJEPAConfig(), key))
        if isinstance(current, bool):
            value = raw_value.lower() in ("1", "true", "yes")
        elif isinstance(current, int):
            value = int(raw_value)
        elif isinstance(current, float):
            value = float(raw_value)
        else:
            value = raw_value
        setattr(cfg, key, value)
    model.to(dtype=torch.bfloat16)
    if a.training_loss_mode:
        # Encoder dropout remains as configured; the real training path also
        # uses train().  Buffers are reset explicitly before every sample.
        model.train()
    else:
        model.eval()  # no dropout; observe uses current-batch stats without history
    raw = model
    pad_id = tok.pad_id
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    gen = mixture_iterator(man["eval"], tok, pad_id, cfg.text_len, cfg.image_size,
                          seed=a.seed, shuffle_buffer=0, include_source=True, augment=False)
    pmap = _param_map(raw)
    pnames = list(pmap)
    # C18 frozen frontend blocks intentionally have requires_grad=False. Keep
    # their names in the report, but autograd.grad must only request trainable
    # representative tensors; frozen entries will be recorded as None.
    params = [pmap[k] if pmap[k].requires_grad else None for k in pnames]
    trainable = [p for p in raw.parameters() if p.requires_grad]
    groups = _param_groups(raw)
    optimizer = make_optimizer(raw, 2e-4, a.optim)
    if blob.get("optimizer"):
        optimizer.load_state_dict(blob["optimizer"])
    full_norm_losses = {x.strip() for x in a.full_norm_losses.split(",") if x.strip()}
    update_losses = {x.strip() for x in a.update_losses.split(",") if x.strip()}
    # Eval mode makes observe use current-batch statistics without writing
    # window/EMA history.  Train-loss mode resets all step buffers per sample
    # below; neither mode commits EMA.  Clear paired rows in both modes.
    if hasattr(raw, "_paired_contrast_rows"):
        raw._paired_contrast_rows = []

    samples = []
    for sample_index in range(a.samples):
        img, ids, source = next(gen)
        img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
        ids = torch.as_tensor(ids).unsqueeze(0).to(device)
        raw.zero_grad(set_to_none=True)
        if a.training_loss_mode:
            raw._reset_ac_buffer()
        with maybe_autocast(device):
            total, parts, stats, contrib, weighted = raw(
                img, ids, pad_id=pad_id, mask_id=tok.mask_id, step=a.step,
                total_steps=a.total_steps,
                diagnostics=bool(a.training_loss_mode),
                return_contrib=True, return_weighted=True)
        keys = [k for k, v in weighted.items() if k in {
            "jepa", "recon", "cross", "cross_pred", "token_spectral",
            "escape_loss", "align_higher", "token_trace_norm", "token_mpr",
            "token_within", "token_within_pr", "token_within_energy",
            "token_pos_pr", "token_pos_energy", "token_center_anchor",
            "token_center_pr", "token_c9", "token_c10", "token_c17",
            "token_c17_img", "gram_anchor", "psi_readout",
            "native_pool", "native_pool_residual", "native_token",
            "psi_var", "psi_h_var", "psi_h_cov", "score_dsm", "score_anchor"}]
        grads = {}
        errors = {}
        for key in keys:
            try:
                active = [(i, p) for i, p in enumerate(params) if p is not None]
                gs = torch.autograd.grad(weighted[key], [p for _, p in active],
                                         retain_graph=True, allow_unused=True)
                by_index = {i: g for (i, _), g in zip(active, gs)}
                grads[key] = {
                    name: (None if by_index.get(i) is None else
                           by_index[i].detach().float().reshape(-1).cpu())
                    for i, (name, _) in enumerate(pmap.items())}
            except RuntimeError as exc:
                errors[key] = str(exc)[:300]

        group_vectors = {}
        group_norms = {}
        full_norms = {}
        for key in sorted(full_norm_losses & set(weighted)):
            try:
                gs = torch.autograd.grad(weighted[key], trainable, retain_graph=True,
                                         allow_unused=True)
                sq = sum(float(g.detach().float().square().sum()) for g in gs if g is not None)
                full_norms[key] = math.sqrt(sq)
                by_id = {id(p): g.detach().float() for p, g in zip(trainable, gs)
                         if g is not None}
                group_vectors[key] = {}
                group_norms[key] = {}
                for group_name, items in groups.items():
                    pieces = [by_id[id(p)].reshape(-1).cpu()
                              for _, p in items if id(p) in by_id]
                    vec = torch.cat(pieces) if pieces else None
                    group_vectors[key][group_name] = vec
                    group_norms[key][group_name] = None if vec is None else float(vec.norm())
            except RuntimeError as exc:
                full_norms[key] = {"error": str(exc)[:200]}
                group_norms[key] = {"error": str(exc)[:200]}

        # One total-gradient pass supplies representative and grouped cosines.
        total_grads = torch.autograd.grad(total, trainable, retain_graph=False,
                                          allow_unused=True)
        total_by_id = {id(p): g.detach().float() for p, g in zip(trainable, total_grads)
                       if g is not None}
        total_flat = {name: (None if id(pmap[name]) not in total_by_id else
                             total_by_id[id(pmap[name])].reshape(-1).cpu())
                      for name in pnames}
        total_group_vectors = {}
        for group_name, items in groups.items():
            pieces = [total_by_id[id(p)].reshape(-1).cpu()
                      for _, p in items if id(p) in total_by_id]
            total_group_vectors[group_name] = torch.cat(pieces) if pieces else None
        group_cos_total = {}
        group_pairwise = {}
        for key, per_group in group_vectors.items():
            group_cos_total[key] = {
                name: _cos(vec, total_group_vectors.get(name))
                for name, vec in per_group.items()}
        for ka, kb in (("token_spectral", "recon"), ("token_spectral", "jepa"),
                       ("token_spectral", "cross"), ("escape_loss", "recon"),
                       ("escape_loss", "jepa"), ("align_higher", "recon"),
                       ("align_higher", "jepa"), ("recon", "jepa")):
            if ka not in group_vectors or kb not in group_vectors:
                continue
            group_pairwise[f"{ka}__{kb}"] = {
                name: _cos(group_vectors[ka][name], group_vectors[kb].get(name))
                for name in groups}

        # Local counterfactual Adafactor updates on shared.core.last only. Clone
        # second-moment state so the real optimizer/checkpoint stays untouched.
        update_name = "shared.core.last"
        update_param = pmap[update_name]
        update_records = {}
        if update_param in optimizer.state:
            p = update_param
            state = deepcopy(optimizer.state[p])
            group = next(g for g in optimizer.param_groups if any(q is p for q in g["params"]))

            def apply_update(grad):
                if grad is None:
                    return None
                q = torch.nn.Parameter(p.detach().clone())
                opt = build_optimizer([q], group["lr"], a.optim)
                st = deepcopy(state)
                # Map saved state onto the cloned parameter.
                opt.state[q] = st
                q.grad = grad.detach().to(device=p.device, dtype=p.dtype).clone()
                before = q.detach().float().reshape(-1).clone()
                opt.step()
                return (q.detach().float().reshape(-1) - before).cpu()

            # Quantized bitsandbytes optimizer state cannot be transplanted into
            # a fresh single-parameter optimizer reliably. Do not report NaN or
            # fabricated Adam updates; gradient geometry remains valid.
            update_records["status"] = (
                "not_computed: saved quantized optimizer state is not safely "
                "portable to a cloned single-parameter optimizer")
        sample = {
            "sample_index": sample_index,
            "source": source,
            "total_loss": float(total.detach()),
            "contrib": {k: float(v) for k, v in contrib.items()},
            "representative_param_names": pnames,
            "grad_norm": {
                key: {name: (None if vec is None else float(vec.norm()))
                      for name, vec in per.items()}
                for key, per in grads.items()},
            "full_trainable_grad_norm": full_norms,
            "group_grad_norm": group_norms,
            "group_cos_to_total": group_cos_total,
            "group_pairwise_cos": group_pairwise,
            "counterfactual_adafactor_update_shared": update_records,
            "cos_to_total_by_param": {
                key: {name: _cos(per.get(name), total_flat.get(name)) for name in pnames}
                for key, per in grads.items()},
            "pairwise_cos": {},
            "errors": errors,
        }
        active_keys = [k for k in keys if k in grads]
        for i, ka in enumerate(active_keys):
            for kb in active_keys[i + 1:]:
                for name in pnames:
                    c = _cos(grads[ka].get(name), grads[kb].get(name))
                    if c is not None:
                        sample["pairwise_cos"][f"{ka}__{kb}"] = sample["pairwise_cos"].get(
                            f"{ka}__{kb}", {})
                        sample["pairwise_cos"][f"{ka}__{kb}"][name] = c
        # C7-N representation gradient is not directly recoverable from parameter
        # gradients; record the actual loss/coverage for boundary checks.
        sample["anchor_info"] = {
            "c7_img_valid": parts.get("token_center_anchor_valid_img"),
            "c7_txt_valid": parts.get("token_center_anchor_valid_txt"),
            "c7_img_online_energy": parts.get("token_center_anchor_online_energy_img"),
            "c7_txt_online_energy": parts.get("token_center_anchor_online_energy_txt"),
            "c9": {key: (float(value.detach().cpu()) if torch.is_tensor(value)
                         else value)
                   for key, value in parts.items() if key.startswith("token_c9_")},
            "c10": {key: (float(value.detach().cpu()) if torch.is_tensor(value)
                          else value)
                    for key, value in parts.items() if key.startswith("token_c10_")},
            "c17": {key: (float(value.detach().cpu()) if torch.is_tensor(value)
                          else value)
                    for key, value in parts.items() if key.startswith("token_c17_")},
            "grouped_within": {
                key: (float(value.detach().cpu()) if torch.is_tensor(value) else value)
                for key, value in stats.items()
                if key.startswith("group_within_")},
            "within_parts": {
                key: (float(value.detach().cpu()) if torch.is_tensor(value) else value)
                for key, value in parts.items()
                if key in {"token_within_pr", "token_within_pr_raw",
                           "token_within_energy", "token_within_energy_raw"}},
        }
        samples.append(sample)
        print(json.dumps({"sample": sample_index, "loss": sample["total_loss"],
                          "full_norms": full_norms,
                          "c7": sample["grad_norm"].get("token_center_anchor")}, indent=2))
        del total, weighted, grads, total_grads, group_vectors, total_group_vectors

    out = {
        "schema": "g1_loss_gradients_v1",
        "ckpt": a.ckpt,
        "checkpoint_step": step_of(blob),
        "seed": a.seed,
        "samples": a.samples,
        "step": a.step,
        "training_loss_mode": bool(a.training_loss_mode),
        "scope": ("Replayed B=1 real batches in "
                  + ("train-loss mode with per-sample reset buffers; no optimizer or "
                     "EMA step" if a.training_loss_mode else "eval/no-history mode")
                  + ". Representative parameter gradients and selected full-trainable "
                  "norms. No optimizer step or historical per-loss Adam decomposition. "
                  "Cosine is not update causality."),
        "samples_records": samples,
    }
    Path(a.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
