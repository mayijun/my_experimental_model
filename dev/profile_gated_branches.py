"""L1 诊断：S1 阶段课程门控为 0 的分支是否仍执行前向/反向，及其耗时占比。

背景（math.md §2.2.8 + training/losses.py forward_losses）：
  - psi_change 门控在 S1/S2（t < curriculum_s3_start=0.55）为 0，但 psi_gen 的 decoder
    前向（losses.py L543-548）与 psi_losses 内的 consist/nontriv 计算不被 gate 守护，
    仅在总损失加权时乘 0 → 前向（及 autograd 反向）仍可能白算。
  - score_anchor 门控在 S1（t < curriculum_s1_end=0.45）为 0，但 score_anchor_loss
    前向（losses.py L571-572）不被 gate 守护。
  - flow 已被 `gates["flow"] > 0` 守护（losses.py L553），不应执行 → 作为阴性对照。

测量：
  M1 每分支前向耗时（CUDA event）+ 调用次数 + 对应 gate 值 → 确认 gate=0 时是否仍执行。
     注：逐分支插桩带同步开销，分支 ms 仅用于「是否执行 + 耗时排序」，不作为绝对占比。
  M2 A/B 全步耗时（单步末单次同步，可靠）：
     Phase A 现状（gate=0 分支照常执行）vs Phase B 模拟 L1（gate=0 时跳过 psi_gen
     decoder 前向 + score_anchor 前向）→ saving% = (A-B)/A。

用法（远程 3B，synthetic 消除 I/O 噪声，张量形状与 real 一致）：
  PYTHONPATH=/root/JEPA HF_HUB_OFFLINE=1 .venv/bin/python dev/profile_gated_branches.py \
      --preset 3b --image-size 256 --batch-size 2 --grad-accum 1 --total-steps 1000 \
      --warmup 2 --profile-steps 6 --device cuda
本地 tiny CPU 验证脚本正确性：
  PYTHONPATH=/home/simon-ma/JEPA .venv/bin/python dev/profile_gated_branches.py \
      --preset tiny --steps-alias 8 --device cpu
诊断代码，不修改生产路径；结果只打印不落盘。
"""
import argparse
import time

import torch

import training.losses as L
from data_prepare.synthetic import build_dataset, synthetic_batch_fn
from model import MultimodalJEPA, build_config
from model.representation import update_target
from training.losses import maybe_autocast
from training.train import make_optimizer

# ── 全局插桩状态 ────────────────────────────────────────────────
_CTX = {
    "step": 0, "total": 1, "cfg": None, "device": torch.device("cpu"),
    "gates": {}, "after_psi": False, "skip": False,
}
_TIMERS = {}       # name -> list[ms]（累计；按步切片）
_DECODER_SHAPE = {}  # name -> tuple(shape)，供 skip 模式构造零张量
_ORIG = {}         # name -> original callable，脚本结束不还原（一次性诊断进程）


def _time(name, fn):
    """执行 fn 并用 CUDA event / perf_counter 计时，记入 _TIMERS[name]。"""
    dev = _CTX["device"]
    if dev.type == "cuda":
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e0.record()
        out = fn()
        e1 = torch.cuda.Event(enable_timing=True); e1.record()
        torch.cuda.synchronize()
        ms = e0.elapsed_time(e1)
    else:
        s = time.perf_counter(); out = fn(); ms = (time.perf_counter() - s) * 1000.0
    _TIMERS.setdefault(name, []).append(ms)
    return out


def _gate(key):
    return float(_CTX["gates"].get(key, 1.0))


def _wrap_module_fn(name):
    """包装 training.losses 模块级函数（forward_losses 按模块全局名调用它们）。"""
    orig = getattr(L, name)
    _ORIG[name] = orig

    def w(*a, **k):
        # score_anchor：S1 gate=0 且 skip 模式 → 返零标量（无梯度），跳过前向
        if name == "score_anchor_loss" and _CTX["skip"] and _gate("score_anchor") == 0.0:
            return torch.zeros((), device=_CTX["device"])
        out = _time(name, lambda: orig(*a, **k))
        if name == "psi_losses":
            _CTX["after_psi"] = True  # 之后的 decoder 调用 = psi_gen
        return out
    setattr(L, name, w)


def _wrap_generic(name, module):
    """通用子模块包装：仅计时（返回值可能是 tuple，不缓存 shape）。"""
    orig = module.forward

    def w(*a, **k):
        return _time(name, lambda: orig(*a, **k))
    module.forward = w


def _wrap_decoder(name, module):
    """decoder 包装：返张量 → 缓存输出 shape 供 skip；区分 psi_gen 阶段调用。"""
    orig = module.forward

    def w(*a, **k):
        in_psi_phase = _CTX["after_psi"]
        tag = f"{name}_psi_gen" if in_psi_phase else name
        # skip 模式 + psi_gen 阶段 + psi_change gate=0 → 跳过 decoder 前向
        if _CTX["skip"] and in_psi_phase and _gate("psi_change") == 0.0:
            shape = _DECODER_SHAPE.get(name)
            if shape is not None:
                # new_zeros 不继承 requires_grad → img_gen 无梯度 → 反向也跳过该分支
                return a[0].new_zeros(shape)
        def run():
            o = orig(*a, **k)
            _DECODER_SHAPE[name] = tuple(o.shape)
            return o
        return _time(tag, run)
    module.forward = w


def _wrap_attr(name, module, attr, decoder=False):
    """包装 model.<attr> 子模块 forward。decoder=True 走 _wrap_decoder。"""
    sub = getattr(module, attr, None)
    if sub is None or not hasattr(sub, "forward"):
        return
    (_wrap_decoder if decoder else _wrap_generic)(name, sub)


def install_probes(model):
    for fn in ["psi_losses", "score_anchor_loss", "denoising_score_loss",
               "alignment_loss", "gram_anchor_loss", "uniformity_loss",
               "variance_loss", "covariance_loss", "gauss_penalty"]:
        if hasattr(L, fn):
            _wrap_module_fn(fn)
    # 主干（在线/目标）—— 通用包装，仅计时
    for attr in ["image_online", "text_online", "image_target", "text_target",
                 "image_predictor", "text_predictor", "embed",
                 "psi_layer", "velocity"]:
        _wrap_attr(attr, model, attr)
    # decoder —— 返张量、需缓存 shape 供 skip、并标记 psi_gen 阶段调用
    for attr in ["image_decoder", "text_decoder"]:
        _wrap_attr(attr, model, attr, decoder=True)
    # decoder 需要 after_psi 标记的特殊 tag 已由 _wrap_decoder 处理；image/text_decoder
    # 会被打上 <name> / <name>_psi_gen 两个 tag。


def run_phase(model, batch_fn, pad_id, mask_id, optimizer, device, cfg,
              total_steps, steps, warmup, skip, label):
    """跑 warmup（不记录）+ steps（记录），返回每步记录列表。"""
    _CTX["skip"] = skip
    raw = model
    records = []
    for i in range(warmup + steps):
        step = i + 1
        _CTX["step"] = step
        _CTX["gates"] = L.curriculum_gates(step, total_steps, cfg)
        _CTX["after_psi"] = False
        start_idx = {k: len(v) for k, v in _TIMERS.items()}
        # 单步整体计时（仅末同步一次，M2 用）
        if device.type == "cuda":
            torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True); e0.record()
        else:
            t0 = time.perf_counter()
        optimizer.zero_grad()
        raw._reset_ac_buffer()
        agg = torch.zeros((), device=device)
        for _ in range(cfg.grad_accum_probe):
            img, txt = batch_fn()
            with maybe_autocast(device):
                loss, parts, stats = model(img, txt, pad_id, mask_id,
                                           step=step, total_steps=total_steps)
            (loss / cfg.grad_accum_probe).backward()
            agg = agg + loss.detach()
        optimizer.step()
        update_target(raw, cfg.ema_decay)
        if device.type == "cuda":
            e1 = torch.cuda.Event(enable_timing=True); e1.record()
            torch.cuda.synchronize()
            step_ms = e0.elapsed_time(e1)
        else:
            step_ms = (time.perf_counter() - t0) * 1000.0
        if i >= warmup:
            rec = {"step": step, "step_ms": step_ms, "gates": dict(_CTX["gates"]),
                   "loss": float(agg.item())}
            for name, vals in _TIMERS.items():
                rec[name] = vals[start_idx.get(name, 0):]
            records.append(rec)
    print(f"\n=== {label} (skip={skip})：{len(records)} 步记录 ===")
    return records


def summarize(records, label):
    if not records:
        return {}
    n = len(records)
    step_ms = sum(r["step_ms"] for r in records) / n
    print(f"[{label}] step_ms 均值={step_ms:.1f}  "
          f"(min={min(r['step_ms'] for r in records):.1f}, "
          f"max={max(r['step_ms'] for r in records):.1f})")
    # 各分支：平均调用次数/步、平均 ms/步
    names = set()
    for r in records:
        names.update(k for k in r if k not in ("step", "step_ms", "gates", "loss"))
    print(f"{'branch':24s} {'calls/step':>10s} {'ms/step':>10s}")
    branch_ms = {}
    for name in sorted(names):
        calls = [len(r[name]) for r in records if name in r]
        mss = [sum(r[name]) for r in records if name in r]
        if not calls:
            continue
        c = sum(calls) / len(records)
        m = sum(mss) / len(records)
        branch_ms[name] = m
        print(f"{name:24s} {c:10.1f} {m:10.2f}")
    # gate
    g = records[-1]["gates"]
    print(f"  末步 gates: psi_change={g.get('psi_change'):.2f} "
          f"score_anchor={g.get('score_anchor'):.2f} flow={g.get('flow'):.2f} "
          f"rate={g.get('rate'):.2f}")
    return {"step_ms": step_ms, "branch_ms": branch_ms}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="3b")
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--total-steps", type=int, default=1000,
                   help="curriculum 归一化用的总步数（大使前若干步处于 S1）")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--profile-steps", type=int, default=6)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data", default="synthetic", choices=["synthetic"])
    p.add_argument("--dataset-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--optim", default="adamw")
    p.add_argument("--lr", type=float, default=1e-4)
    args = p.parse_args()

    device = torch.device(args.device)
    overrides = {}
    if args.image_size is not None:
        overrides["image_size"] = args.image_size
    cfg = build_config(args.preset, **overrides)
    cfg.grad_accum_probe = args.grad_accum  # 仅本脚本用，不污染 cfg 落盘
    _CTX["device"] = device
    _CTX["cfg"] = cfg
    _CTX["total"] = args.total_steps

    # 数据（synthetic：与 real 同张量形状，消除 I/O 噪声）
    images, caption_ids, _, tokenizer = build_dataset(
        args.dataset_size, cfg.image_size, cfg.text_len, seed=args.seed)
    pad_id, mask_id = tokenizer.pad_id, tokenizer.mask_id
    batch_fn = synthetic_batch_fn(images, caption_ids, args.batch_size, device)

    model = MultimodalJEPA(cfg, tokenizer.vocab_size).to(device)
    model.train()
    optimizer = make_optimizer(model, args.lr, args.optim)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"preset={args.preset} image={cfg.image_size} patch={cfg.patch_size} "
          f"N={cfg.n_patches} depth={cfg.depth} d={cfg.dim} d_hidden={cfg.width} "
          f"| params {total/1e6:.1f}M (train {trainable/1e6:.1f}M) "
          f"| device={device} batch={args.batch_size} grad_accum={args.grad_accum}")
    print(f"curriculum: s1_end={cfg.curriculum_s1_end} s3_start={cfg.curriculum_s3_start} "
          f"rho_start={cfg.curriculum_rho_start} flow_in_pretrain={cfg.flow_in_pretrain}")
    print(f"total_steps={args.total_steps} → 前 {int(cfg.curriculum_s1_end*args.total_steps)} 步 S1 "
          f"(psi_change=0,score_anchor=0,flow=0)；"
          f"前 {int(cfg.curriculum_s3_start*args.total_steps)} 步 psi_change=0")

    install_probes(model)

    # M2：A 现状 / B 模拟 L1
    recA = run_phase(model, batch_fn, pad_id, mask_id, optimizer, device, cfg,
                     args.total_steps, args.profile_steps, args.warmup,
                     skip=False, label="Phase A 现状（gate=0 分支照常执行）")
    sumA = summarize(recA, "A")
    recB = run_phase(model, batch_fn, pad_id, mask_id, optimizer, device, cfg,
                     args.total_steps, args.profile_steps, args.warmup,
                     skip=True, label="Phase B 模拟 L1（gate=0 跳过 psi_gen decoder + score_anchor）")
    sumB = summarize(recB, "B")

    print("\n========== M2 结论：模拟 L1 的全步节省 ==========")
    if sumA.get("step_ms") and sumB.get("step_ms"):
        saving = sumA["step_ms"] - sumB["step_ms"]
        pct = saving / sumA["step_ms"] * 100.0
        print(f"  A 现状  step_ms = {sumA['step_ms']:.1f}")
        print(f"  B 模拟  step_ms = {sumB['step_ms']:.1f}")
        print(f"  节省    = {saving:.1f} ms/step  ({pct:+.2f}%)")
    # M1：从 Phase A 确认 gate=0 分支是否执行
    print("\n========== M1 结论：S1 门控为 0 的分支是否仍执行前向（Phase A）==========")
    bA = sumA.get("branch_ms", {})
    def rep(name):
        return f"{bA.get(name, 0.0):.2f} ms/step" if bA.get(name, 0) > 0 else "未执行"
    print(f"  score_anchor  (gate=0 in S1): {rep('score_anchor_loss')}")
    print(f"  image_decoder psi_gen (gate psi_change=0): {rep('image_decoder_psi_gen')}")
    print(f"  text_decoder  psi_gen (gate psi_change=0): {rep('text_decoder_psi_gen')}")
    print(f"  flow          (gate=0, 应被守护不执行): {rep('flow')}（无独立探针，见下）")
    # flow 阴性对照：检查 denoising_score_loss 始终执行 vs flow 模块是否被调用
    print(f"  [对照] denoising_score_loss（应始终执行）: {rep('denoising_score_loss')}")


if __name__ == "__main__":
    main()
