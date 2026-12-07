#!/usr/bin/env python3
"""C22: short alternating optimization diagnostic on a restored checkpoint.

Phase A: train only cross-modal readers + image/text decoders.
Phase B: freeze those modules; train only encoder heads + cores (and predictor
for JEPA). Frontends, targets and anchors stay frozen throughout.

This is deliberately a dev diagnostic, not a production schedule. The full
optimizer and its historical moments are retained; requires_grad only selects
which parameters receive updates. No M-bar reset, EMA reset, data enlargement,
or new loss is introduced. Each phase saves a complete checkpoint and a JSON
record. Evaluation is invoked separately with the existing fixed probes.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import load_blob, restore_tok  # noqa: E402
from training.train import make_optimizer, train, save_checkpoint  # noqa: E402


def select_parameters(model, phase):
    """Return trainable parameters and a stable human-readable scope."""
    for p in model.parameters():
        p.requires_grad_(False)
    if phase == "reader_decoder":
        modules = [model.txt_from_img, model.img_from_txt,
                   model.text_decoder, model.image_decoder]
        names = ["txt_from_img", "img_from_txt", "text_decoder", "image_decoder"]
    elif phase == "head_core":
        modules = [model.text_online.head, model.image_online.head,
                   model.text_online.core, model.image_online.core,
                   model.predictor]
        names = ["text_head", "image_head", "text_core", "image_core", "predictor"]
        if getattr(model, "shared_online", None) is not None:
            # share_trunk=True 时两个 encoder.core 已指向 shared_online；
            # 显式加入并去重，避免阶段 B 实际只训练 heads+predictor。
            modules.append(model.shared_online)
            names.append("shared_online")
    elif phase == "joint":
        # 保留构造时的原始可训练集合（C18 前端仍冻结，target/anchor 仍冻结）。
        for p in model.parameters():
            if id(p) in model._probe_original_trainable:
                p.requires_grad_(True)
        return [p for p in model.parameters() if p.requires_grad], ["original_trainable"]
    else:
        raise ValueError(f"unknown phase: {phase}")
    params = []
    seen = set()
    for module in modules:
        for p in module.parameters():
            p.requires_grad_(True)
            if id(p) not in seen:
                params.append(p)
                seen.add(id(p))
    return params, names


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--phase", choices=["reader_decoder", "head_core", "joint"], required=True)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--start-step", type=int, default=100,
                    help="absolute train() step for PAC/curriculum schedule")
    ap.add_argument("--schedule-steps", type=int, default=100,
                    help="keep the restored late-training PAC phase; no new warmup")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--optim", default="adamw8bit")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shuffle-buffer", type=int, default=10000)
    ap.add_argument("--data-skip", type=int, default=0,
                    help="skip this many training samples before replay; use 100 after a 25-step/g=4 phase for a non-overlapping second phase")
    ap.add_argument("--output-ckpt", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA；该诊断使用真实 0.3B checkpoint")
    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg = __import__("model.config", fromlist=["config_from_checkpoint"]).config_from_checkpoint(blob["cfg"])
    tok = restore_tok(blob)
    from model.jepa import MultimodalJEPA
    model = MultimodalJEPA(cfg, blob["vocab_size"]).to(device)
    model.load_state_dict_for_restore(blob["model"])
    model.restore_missing_targets_from_online(blob["model"])
    if blob.get("memory_bank"):
        model.memory_bank.load_state_dict(blob["memory_bank"])
        model.memory_bank.to(device)
    model._probe_original_trainable = {
        id(p) for p in model.parameters() if p.requires_grad}
    params, names = select_parameters(model, a.phase)
    # 保留完整 PAC 参数组与历史 state；冻结参数 grad=None，AdamW 会跳过更新。
    # 不能在这里按阶段重建/过滤组，否则 load_state_dict 的组大小和顺序不匹配。
    optimizer = make_optimizer(model, a.lr, a.optim)
    if blob.get("optimizer"):
        state = __import__("training.train", fromlist=["_cast_floating"])._cast_floating(
            blob["optimizer"], torch.float32)
        optimizer.load_state_dict(state)

    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    gen = mixture_iterator(man["train"], tok, tok.pad_id, cfg.text_len, cfg.image_size,
                          seed=a.seed, shuffle_buffer=a.shuffle_buffer,
                          include_source=True)
    for _ in range(a.data_skip):
        next(gen)

    def batch_fn():
        img, ids, _source = next(gen)
        img = img.unsqueeze(0).to(device)
        ids = torch.as_tensor(ids).unsqueeze(0).to(device)
        return img, ids

    trainable_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
    selected_ids = {id(p) for p in params}
    actually_trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    if selected_ids != actually_trainable_ids:
        raise RuntimeError("phase scope mismatch: selected parameters and requires_grad differ")
    if not any(name == "shared_online" for name in names) and getattr(model, "shared_online", None) is not None:
        raise RuntimeError("share_trunk model must explicitly include shared_online in head_core phase")
    # --seed 同时固定训练掩码使用的 Torch RNG；否则同名 seed 只控制数据流，
    # 不同阶段/重复运行仍会看到不同随机 mask，不能作逐样本配对比较。
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    t0 = time.time()
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(a.logdir)
    train(model, batch_fn, pad_id=tok.pad_id, mask_id=tok.mask_id,
          device=device, steps=a.start_step + a.steps, start_step=a.start_step,
          lr=a.lr, optim=a.optim, writer=writer, optimizer=optimizer,
          max_grad_norm=a.max_grad_norm, grad_accum=a.grad_accum,
          diag_every=25, schedule_steps=a.schedule_steps)
    elapsed = time.time() - t0
    writer.flush()
    writer.close()
    save_checkpoint(a.output_ckpt, model, cfg, blob["vocab_size"],
                    tokenizer_meta=blob.get("tokenizer_meta"), save_dtype="bf16",
                    optimizer=optimizer, step=a.start_step + a.steps)
    record = {
        "phase": a.phase, "modules": names, "steps": a.steps,
        "start_step": a.start_step, "end_step": a.start_step + a.steps,
        "grad_accum": a.grad_accum, "data_skip": a.data_skip,
        "samples_consumed_this_phase": a.steps * a.grad_accum,
        "mask_rng": "torch.manual_seed(seed)+torch.cuda.manual_seed_all(seed) before train()",
        "trainable_params": trainable_before,
        "selected_param_tensors": len(params),
        "scope_revision": "shared_online_explicit_v2",
        "elapsed_sec": elapsed, "seconds_per_optimizer_step": elapsed / a.steps,
        "init_ckpt": a.ckpt, "output_ckpt": a.output_ckpt,
        "optimizer_state": ("restored when present; full PAC groups and historical moments "
                            "retained; requires_grad selects updated parameters"),
        "boundary": ("Only the selected modules receive parameter updates. requires_grad=False "
                     "does not cut gradient flow through frozen modules in head_core phase. "
                     "No M-bar/EMA reset or data/batch enlargement. Short diagnostic, not convergence."),
    }
    Path(a.output_json).write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
