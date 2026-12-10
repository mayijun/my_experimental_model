#!/usr/bin/env python3
"""Profile real B=1 loss forward/backward with reversible M-bar observations.

No optimizer/EMA step and no checkpoint write.  The memory bank is restored after
each timed call so diagnostic and non-diagnostic runs see the same history.  This
measures microbatch compute, not full optimizer-step wall time or data loading.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev.common.ckpt import build_model, load_blob  # noqa: E402
from training.losses import forward_losses, maybe_autocast  # noqa: E402


def snapshot_memory(raw):
    return {
        key: {field: value.detach().cpu().clone() if torch.is_tensor(value) else value
              for field, value in entry.items()}
        for key, entry in raw.memory_bank._entries.items()
    }


def restore_memory(raw, snapshot):
    bank = raw.memory_bank
    bank._entries = {
        key: {field: value.to(bank._device) if torch.is_tensor(value) else value
              for field, value in entry.items()}
        for key, entry in snapshot.items()
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--grad-checkpoint", type=int, choices=[0, 1], default=-1,
                    help="override checkpoint GC before model construction; -1 preserves cfg")
    ap.add_argument("--rng-seed", type=int, default=123)
    ap.add_argument("--siglip-pos-cache", choices=["on", "off"], default="on",
                    help="toggle frozen SigLIP position-table interpolation cache for A/B timing")
    ap.add_argument("--model-dtype", choices=["fp32", "bf16"], default="fp32",
                    help="fp32 matches train.py parameters under autocast; bf16 reproduces C147's explicit model.to(bf16)")
    ap.add_argument("--image-dtype", choices=["fp32", "bf16"], default="fp32",
                    help="fp32 matches real_batch_fn; bf16 reproduces the earlier C147 profile input cast")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--profile-output", default="/tmp/jepa_train_profile.txt")
    ap.add_argument("--trace-output", default="",
                    help="optional Chrome trace JSON; only written when --profile")
    ap.add_argument("--profile-stack-depth", type=int, default=8,
                    help="Python stack grouping rows; 0 disables stack grouping")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    blob = load_blob(args.ckpt)
    if args.grad_checkpoint >= 0:
        gc_value = bool(args.grad_checkpoint)
        if isinstance(blob["cfg"], dict):
            blob["cfg"]["grad_checkpoint"] = gc_value
        else:
            setattr(blob["cfg"], "grad_checkpoint", gc_value)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.train()
    model_dtype = torch.bfloat16 if args.model_dtype == "bf16" else torch.float32
    image_dtype = torch.bfloat16 if args.image_dtype == "bf16" else torch.float32
    model.to(dtype=model_dtype)
    raw = model
    pos_cache_embeddings = []
    for module in model.modules():
        embeddings = getattr(module, "vision_model", None)
        embeddings = getattr(embeddings, "embeddings", None)
        if embeddings is not None and hasattr(embeddings, "_jepa_pos_cache_enabled"):
            embeddings._jepa_pos_cache_enabled = args.siglip_pos_cache == "on"
            pos_cache_embeddings.append(embeddings)
    manifest = json.loads(Path(args.manifest).read_text())
    from data_prepare.hf_datasets import mixture_iterator
    gen = mixture_iterator(manifest["train"], tok, tok.pad_id, cfg.text_len,
                           cfg.image_size, seed=args.seed, shuffle_buffer=0,
                           include_source=True, augment=False)
    for _ in range(args.skip):
        next(gen)
    item = next(gen)
    img, ids = item[0], item[1]
    region_meta = getattr(gen, "last_regions", None)
    img = img.unsqueeze(0).to(device, dtype=image_dtype)
    ids = torch.as_tensor(ids).unsqueeze(0).to(device)
    if getattr(raw.sequence_mean_memory, "capacity", 0):
        raise SystemExit("profiler currently requires sequence FIFO capacity=0")
    initial = snapshot_memory(raw)

    def run(diagnostics):
        restore_memory(raw, initial)
        raw._reset_ac_buffer()
        model.zero_grad(set_to_none=True)
        torch.manual_seed(args.rng_seed)
        torch.cuda.manual_seed_all(args.rng_seed)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(args.rng_seed)
            torch.cuda.manual_seed_all(args.rng_seed)
            with maybe_autocast(device):
                loss, _parts, _stats = forward_losses(
                    model, img, ids, tok.pad_id, tok.mask_id,
                    step=100, total_steps=100, diagnostics=diagnostics,
                    return_contrib=False, region_meta=region_meta)
            loss.backward()
        end.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(end)), float(loss.detach())

    result = {"ckpt": args.ckpt,
              "protocol": "B=1 fwd+bwd, no optimizer/EMA; CUDA autocast bf16",
              "model_dtype": args.model_dtype, "image_dtype": args.image_dtype,
              "siglip_pos_cache": args.siglip_pos_cache,
              "siglip_pos_cache_modules": len(pos_cache_embeddings),
              "runs": {}}
    for diagnostics in (False, True):
        torch.cuda.reset_peak_memory_stats()
        times = []
        losses = []
        for i in range(args.warmup + args.repeat):
            ms, loss = run(diagnostics)
            if i >= args.warmup:
                times.append(ms)
                losses.append(loss)
        key = "diagnostics" if diagnostics else "no_diagnostics"
        result["runs"][key] = {"times_ms": times, "losses": losses,
                               "median_ms": sorted(times)[len(times) // 2],
                               "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9}
        print(key, result["runs"][key], flush=True)

    if args.profile:
        activities = [torch.profiler.ProfilerActivity.CPU,
                      torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(
                activities=activities, record_shapes=True,
                with_stack=args.profile_stack_depth > 0) as prof:
            run(True)
        averages = prof.key_averages(group_by_stack_n=max(args.profile_stack_depth, 0))
        table = averages.table(sort_by="self_cuda_time_total", row_limit=35)
        Path(args.profile_output).write_text(table)
        cpu_table = averages.table(sort_by="self_cpu_time_total", row_limit=60)
        Path(args.profile_output + ".cpu.txt").write_text(cpu_table)
        if args.trace_output:
            prof.export_chrome_trace(args.trace_output)
        print(table)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
