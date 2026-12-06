"""诊断 checkpoint 权重健康度、逐层训练程度与塌缩迹象（dev 只读）。

用法:
  python dev/analyze_ckpt_params.py /path/to/ckpt.pt
  python dev/analyze_ckpt_params.py ckpt.pt --per-layer --memory-spectrum
  python dev/analyze_ckpt_params.py ckpt.pt --per-layer --compare-init-seed 42
  python dev/analyze_ckpt_params.py ckpt.pt --per-layer --layer-svd

远程 CPU 加载；默认不构建完整模型。--compare-init-seed 会按 ckpt cfg 重建同 seed
初始模型（1B 约需十几 GB CPU 内存），用于区分「未训练/冻结」与「训练后小幅更新」。
"""
import argparse, collections, math, re, sys
from pathlib import Path
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_ap = argparse.ArgumentParser(
    description="checkpoint 权重健康度、逐层训练程度与反塌缩协方差谱体检（只读）")
_ap.add_argument("checkpoint", help="checkpoint 路径（.pt）")
_ap.add_argument("--per-layer", action="store_true", help="逐 block 打印 LN/SSM/矩阵与更新统计")
_ap.add_argument("--layer-svd", action="store_true", help="逐层对一个关键方阵计算 SVD（较慢）")
_ap.add_argument("--compare-init-seed", type=int, default=None,
                 help="重建同 seed 初始模型，计算逐层相对更新量与精确未变张量数")
_ap.add_argument("--memory-spectrum", action="store_true",
                 help="分析 ckpt memory_bank 中各表征空间的协方差谱")
_ap.add_argument("--memory-scales", default="window,ema_slow",
                 help="逗号分隔的 memory_bank 尺度（默认 window,ema_slow）")
ARGS = _ap.parse_args()
CKPT = ARGS.checkpoint

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
sd = ck["model"]
cfg = ck.get("cfg", {})
step = ck.get("step", "?")
print(f"=== {CKPT}  step={step} ===")


def canon_key(k):
    """去掉 torch.compile 的 _orig_mod 前缀，便于与原始模块名对齐。"""
    return k.replace("._orig_mod.", ".").replace("_orig_mod.", "")


sd_c = {canon_key(k): v for k, v in sd.items()}

# ---------- 1. cfg 关键项 ----------
print("\n--- cfg 关键项 ---")
for k in ["preset", "dim", "hidden_dim", "depth", "attn_layers", "heads", "image_size",
          "patch_size", "share_trunk", "anchor_modality",
          "escape_loss_weight", "escape_loss_tau",
          "spectral_reg", "token_spectral_weight", "token_trace_norm_weight",
          "token_mpr_weight", "token_mpr_r_cap", "token_mpr_eps",
          "token_corr_weight", "token_corr_var_eps", "higher_order_weight",
          "gram_anchor_weight", "token_anchor_weight",
          "token_center_anchor_weight", "token_center_anchor_min_energy",
          "token_center_pr_weight", "token_center_pr_r_cap",
          "token_center_pr_energy_low", "token_center_pr_energy_high",
          "token_c9_weight", "token_c9_r_cap", "token_c9_eta",
          "token_c9_r99_fraction",
          "token_c10_weight", "token_c10_alpha", "token_c10_r_cap",
          "recon_weight", "cross_weight", "jepa_weight", "pac_z_lr_scale",
          "batch_size", "grad_accum", "optim"]:
    if k in cfg:
        print(f"  {k} = {cfg[k]}")

# ---------- 2. 全局健康 ----------
print("\n--- 全局健康 ---")
n_tensors = len(sd)
n_nan = n_inf = 0
total_elems = 0
dtype_count = collections.Counter()
for k, v in sd.items():
    if not isinstance(v, torch.Tensor):
        continue
    dtype_count[str(v.dtype)] += 1
    total_elems += v.numel()
    if not torch.is_floating_point(v):
        continue
    if torch.isnan(v).any():
        n_nan += 1
    if torch.isinf(v).any():
        n_inf += 1
print(f"  tensors={n_tensors}  total_elems={total_elems/1e6:.1f}M  dtypes={dict(dtype_count)}")
print(f"  NaN tensors={n_nan}  Inf tensors={n_inf}")

# ---------- 3. 按顶层模块前缀分组统计 ----------
print("\n--- 按模块前缀权重统计（仅含 'weight' 的 2D 张量: abs-mean / std / global-norm）---")
groups = collections.defaultdict(list)
for k, v in sd.items():
    if isinstance(v, torch.Tensor) and v.ndim == 2 and k.endswith("weight"):
        pref = canon_key(k).split(".")[0]
        groups[pref].append((k, v))


def stat(t):
    tf = t.detach().float()
    return tf.abs().mean().item(), tf.std().item(), tf.norm().item(), tf.numel()


for pref, lst in sorted(groups.items()):
    absm, std, nm, ne = 0.0, 0.0, 0.0, 0
    n_dead = 0
    for k, v in lst:
        a, s, n, e = stat(v)
        absm += a * e
        std += s * e
        nm += n * n
        ne += e
        if n < 1e-6:
            n_dead += 1
    absm /= max(ne, 1)
    std /= max(ne, 1)
    nm = math.sqrt(nm)
    print(f"  [{pref:28s}] mats={len(lst):4d} elems={ne/1e6:7.1f}M  "
          f"abs-mean={absm:.4e}  std={std:.4e}  ||W||_F={nm:.3f}  near-zero-mats={n_dead}")

# ---------- 4. 可选：重建同 seed 初始模型，计算真实更新量 ----------
initial_named = None
if ARGS.compare_init_seed is not None:
    print(f"\n--- 重建初始模型（seed={ARGS.compare_init_seed}）以计算更新量 ---")
    try:
        from model import MultimodalJEPA
        from model.config import config_from_checkpoint
        torch.manual_seed(ARGS.compare_init_seed)
        mcfg = config_from_checkpoint(cfg)
        init_model = MultimodalJEPA(mcfg, ck["vocab_size"])
        initial_named = dict(init_model.named_parameters())
        print(f"  初始模型参数张量={len(initial_named)}；将与 ckpt 同名参数比较。")
    except Exception as e:
        print(f"  [warn] 初始模型重建失败，跳过更新量比较: {type(e).__name__}: {e}")
        initial_named = None

# ---------- 5. 逐层统计 ----------
_BLOCK_RE = re.compile(r"^(.*?)\.blocks\.(\d+)\.(.*)$")


def _new_rec():
    return {"mats": 0, "elems": 0, "sq": 0.0, "ln_dev": [], "ln_bias": [],
            "alog": [], "d2": 0.0, "w02": 0.0, "compared": 0,
            "unchanged": 0, "param_tensors": 0}


def _update_rec(rec, key, suffix, v):
    """v 是 ckpt 张量；suffix 是 blocks.i. 之后的名字。"""
    if not isinstance(v, torch.Tensor):
        return
    is_ln_w = ("norm" in suffix and suffix.endswith("weight") and v.ndim == 1)
    is_ln_b = ("norm" in suffix and suffix.endswith("bias") and v.ndim == 1)
    if is_ln_w:
        rec["ln_dev"].append(float((v.float() - 1.0).abs().mean()))
    if is_ln_b:
        rec["ln_bias"].append(float(v.float().abs().mean()))
    if suffix == "A_log":
        rec["alog"].append(float(v.float().abs().mean()))
    if v.ndim == 2 and suffix.endswith("weight"):
        vf = v.float()
        rec["mats"] += 1
        rec["elems"] += v.numel()
        rec["sq"] += float((vf * vf).sum())
    if initial_named is not None:
        p0 = initial_named.get(key)
        if p0 is not None and tuple(p0.shape) == tuple(v.shape):
            rec["param_tensors"] += 1
            wf = v.float()
            w0f = p0.detach().float()
            d = wf - w0f
            rec["d2"] += float((d * d).sum())
            rec["w02"] += float((w0f * w0f).sum())
            rec["compared"] += 1
            # 保存为 bf16 会引入量化差；与「同 dtype 的初值」逐位相等才能证明完全未更新。
            w0_cast = p0.detach().to(dtype=v.dtype)
            if torch.equal(v, w0_cast):
                rec["unchanged"] += 1


if ARGS.per_layer:
    print("\n--- 逐层训练程度 ---")
    print("  说明: ln_dev=LN weight 相对初值 1 的平均|Δ|；ln_bias=LN bias 平均|b|；"
          "A_log 初值 0。")
    print("        du_rel=||W-W0||/||W0||（含 bf16 存盘量化底噪，约 0.2–0.4%）；"
          "unchanged=与初值逐位相同的张量数。")
    by_group = collections.defaultdict(dict)
    for orig_k, v in sd.items():
        k = canon_key(orig_k)
        m = _BLOCK_RE.match(k)
        if not m:
            continue
        pref, idx, suffix = m.group(1), int(m.group(2)), m.group(3)
        # share_trunk 时 image/text_online.core 是 shared_online 的重复 state_dict 入口。
        if cfg.get("share_trunk") and pref in ("image_online.core", "text_online.core"):
            continue
        by_group[pref].setdefault(idx, _new_rec())
        _update_rec(by_group[pref][idx], k, suffix, v)

    for pref in sorted(by_group):
        blocks = by_group[pref]
        print(f"\n  [{pref}] blocks={len(blocks)}")
        hdr = (f"   {'layer':>5s} {'type':>4s} {'mats':>4s} {'w_rms':>9s} "
               f"{'ln_dev':>9s} {'ln_bias':>9s} {'A_log':>8s}")
        if initial_named is not None:
            hdr += f" {'du_rel':>9s} {'unchanged':>10s}"
        if ARGS.layer_svd:
            hdr += f" {'s1':>9s} {'stableR':>8s} {'rank99':>7s}"
        print(hdr)
        agg = _new_rec()
        for i in sorted(blocks):
            r = blocks[i]
            w_rms = math.sqrt(r["sq"] / max(r["elems"], 1))
            ln_dev = float(np.mean(r["ln_dev"])) if r["ln_dev"] else float("nan")
            ln_bias = float(np.mean(r["ln_bias"])) if r["ln_bias"] else float("nan")
            alog = float(np.mean(r["alog"])) if r["alog"] else float("nan")
            typ = "attn" if i < int(cfg.get("attn_layers", 0)) and (
                "decoder" not in pref or i < int(cfg.get("attn_layers", 0))) else "ssm"
            if "velocity" in pref:
                typ = "dit"
            line = (f"   {i:5d} {typ:>4s} {r['mats']:4d} {w_rms:9.4e} "
                    f"{ln_dev:9.3e} {ln_bias:9.3e} {alog:8.3e}")
            if initial_named is not None:
                du = math.sqrt(r["d2"] / max(r["w02"], 1e-30)) if r["w02"] > 0 else float("nan")
                line += f" {du:9.4e} {r['unchanged']:4d}/{r['compared']:<5d}"
            if ARGS.layer_svd:
                # 每层取 attn.out（attn）或 mlp.2（SSM/DiT）作为关键残差投影。
                cand_suffix = "attn.out.weight" if typ == "attn" else "mlp.2.weight"
                cand = None
                for orig_k, v in sd.items():
                    k = canon_key(orig_k)
                    if k == f"{pref}.blocks.{i}.{cand_suffix}":
                        cand = v
                        break
                if cand is not None and cand.ndim == 2:
                    W = cand.float()
                    try:
                        s = torch.linalg.svdvals(W)
                        s = s.sort(descending=True).values
                        s1 = float(s[0])
                        stable = float((s * s).sum() / (s1 * s1))
                        csum = torch.cumsum(s * s, 0)
                        rank99 = int((csum <= 0.99 * csum[-1]).sum().item() + 1)
                        line += f" {s1:9.3e} {stable:8.1f} {rank99:4d}/{len(s):<3d}"
                    except Exception as e:
                        line += f"  SVD_FAIL:{type(e).__name__}"
            print(line)
            for fld in ("mats", "elems", "sq", "d2", "w02", "compared", "unchanged", "param_tensors"):
                agg[fld] += r[fld]
        if initial_named is not None and agg["w02"] > 0:
            du = math.sqrt(agg["d2"] / agg["w02"])
            print(f"   GROUP_UPDATE du_rel={du:.5e}  unchanged={agg['unchanged']}/{agg['compared']}")

# ---------- 6. memory_bank 协方差谱 ----------
if ARGS.memory_spectrum:
    print("\n--- memory_bank 各空间协方差谱（ckpt 保存时的跨样本矩）---")
    mb = ck.get("memory_bank") or {}
    scales = [s.strip() for s in ARGS.memory_scales.split(",") if s.strip()]
    if not isinstance(mb, dict) or not mb:
        print("  (ckpt 无 memory_bank)")
    else:
        print("  n=有效样本数；std_med/dead<.02 看逐维幅度；λtop1/PR/rank99 看谱坍塌；"
              "corrPR 去除整体尺度后看维度相关性。")
        print(f"  {'modality':6s} {'space':7s} {'scale':9s} {'n':>8s} {'d':>4s} "
              f"{'std_med':>9s} {'std_min':>9s} {'dead.02':>8s} "
              f"{'λtop1%':>8s} {'PR':>7s} {'r99':>5s} {'corrTop1%':>9s} {'corrPR':>7s}")
        keys = sorted(mb.keys())
        seen = set()
        for full in keys:
            if not full.endswith("_n"):
                continue
            base = full[:-2]
            parts = base.split("::")
            if len(parts) != 3:
                continue
            mod, space, scale = parts
            if scale not in scales:
                continue
            n = float(mb[full].float().item()) if torch.is_tensor(mb[full]) else float(mb[full])
            if n < 2:
                continue
            C = mb.get(base + "_C")
            if not torch.is_tensor(C) or C.ndim != 2:
                continue
            cdim = C.shape[0]
            if (mod, space, scale) in seen:
                continue
            seen.add((mod, space, scale))
            Cf = C.float()
            var = Cf.diagonal() / max(n, 1.0)
            std = var.clamp_min(0).sqrt()
            cov = Cf / max(n - 1.0, 1.0)
            cov = 0.5 * (cov + cov.t())
            try:
                ev = torch.linalg.eigvalsh(cov).clamp_min(0).flip(0)
            except Exception as e:
                print(f"  {mod:6s} {space:7s} {scale:9s} eig failed: {e}")
                continue
            total = float(ev.sum())
            top1 = float(ev[0] / total) if total > 0 else float("nan")
            pr = (total * total / float((ev * ev).sum())) if float((ev * ev).sum()) > 0 else 0.0
            csum = torch.cumsum(ev, 0)
            r99 = int((csum <= 0.99 * total).sum().item() + 1) if total > 0 else 0
            dsafe = std.clamp_min(1e-8)
            corr = cov / (dsafe.unsqueeze(1) * dsafe.unsqueeze(0))
            corr = 0.5 * (corr + corr.t())
            try:
                cev = torch.linalg.eigvalsh(corr).clamp_min(0).flip(0)
                ctot = float(cev.sum())
                ctop1 = float(cev[0] / ctot) if ctot > 0 else float("nan")
                cpr = ctot * ctot / float((cev * cev).sum()) if float((cev * cev).sum()) > 0 else 0.0
            except Exception:
                ctop1, cpr = float("nan"), float("nan")
            dead = float((std < 0.02).float().mean())
            print(f"  {mod:6s} {space:7s} {scale:9s} {n:8.1f} {cdim:4d} "
                  f"{float(std.median()):9.4f} {float(std.min()):9.4f} {dead:8.2%} "
                  f"{top1:8.1%} {pr:7.1f} {r99:5d} {ctop1:9.1%} {cpr:7.1f}")

# ---------- 7. 塌缩关键层 SVD 谱（默认保留原有行为）----------
def find_keys(substr):
    return [k for k in sd if substr in k and isinstance(sd[k], torch.Tensor) and sd[k].ndim == 2]


def svd_report(label, keys, topk=12):
    if not keys:
        print(f"  [{label}] (none)")
        return
    print(f"\n--- SVD 谱: {label} ({len(keys)} 矩阵) ---")
    for k in keys[:8]:
        W = sd[k].detach().float()
        try:
            s = torch.linalg.svdvals(W)
        except Exception as e:
            print(f"  {k}: svd failed {e}")
            continue
        s = s.sort(descending=True).values
        s1 = s[0].item() if len(s) else 0.0
        cumsum = torch.cumsum(s ** 2, 0)
        total = cumsum[-1].item() if len(cumsum) else 0.0
        eff = (cumsum <= 0.99 * total).sum().item() + 1 if total > 0 else len(s)
        top = ", ".join(f"{x:.3f}" for x in s[:topk].tolist())
        print(f"  {k:65s} shape={tuple(W.shape)}  s1={s1:.3e}  rank99={eff}/{len(s)}  top=[{top}]")


svd_report("对齐投影 embed", find_keys("embed.") + [
    k for k in sd if "embed" in k and k.endswith("weight") and sd[k].ndim == 2])
svd_report("共享 Z-JEPA predictor", find_keys("predictor."))
last_blk = max([int(m.group(2)) for k in sd
                if (m := _BLOCK_RE.match(canon_key(k)))
                and m.group(1) == "shared_online"], default=-1)
svd_report(f"主干最后一层 block{last_blk}",
           [k for k in sd if f"shared_online.blocks.{last_blk}." in canon_key(k)
            and k.endswith("weight") and sd[k].ndim == 2])
svd_report("mean_pool / 投影头",
           [k for k in sd if ("pool" in k.lower() or "proj" in k.lower())
            and k.endswith("weight") and sd[k].ndim == 2][:10])

# ---------- 8. optimizer 死参数检测 ----------
print("\n--- optimizer 死参数检测（梯度二阶矩 ≈ 0 = 长期无梯度）---")
opt = ck.get("optimizer", {})
state = opt.get("state", {}) if isinstance(opt, dict) else {}
pg = opt.get("param_groups", []) if isinstance(opt, dict) else []
if not isinstance(opt, dict):
    print("  optimizer=None（此 ckpt 未保存优化器；无法从二阶矩判断逐层梯度）")
print(f"  param_groups={len(pg)}  state_entries={len(state)}")
for i, g in enumerate(pg):
    pkeys = g.get("params", [])
    print(f"  group{i} name={g.get('name', '?')} n_params={len(pkeys)} lr={g.get('lr')}")
dead = alive = no_state = 0
sq_norms = []
for pid, st in state.items():
    if not isinstance(st, dict):
        no_state += 1
        continue
    sq = None
    for cand in ["exp_avg_sq", "v", "exp_avg"]:
        if cand in st and isinstance(st[cand], torch.Tensor):
            sq = st[cand]
            break
    if sq is None:
        no_state += 1
        continue
    nm = sq.detach().float().norm().item()
    sq_norms.append(nm)
    if nm < 1e-12:
        dead += 1
    else:
        alive += 1
print(f"  state-with-moment={alive+dead}  dead(≈0)={dead}  alive={alive}  no_state_tensor={no_state}")
if sq_norms:
    arr = np.array(sq_norms)
    print(f"  ||grad_2nd_moment||  min={arr.min():.3e}  median={np.median(arr):.3e}  max={arr.max():.3e}")
    print(f"  分布: <1e-10:{(arr<1e-10).sum()}  <1e-8:{(arr<1e-8).sum()}  "
          f"<1e-6:{(arr<1e-6).sum()}  <1e-4:{(arr<1e-4).sum()}  of {len(arr)}")
print("\n[done]")
