"""精确拆解 EMA run 的总 loss 构成，定位 loss 过大的来源。
用 pairalign checkpoint 的 cfg 权重（同 3b scratch 系列，EMA run 仅额外加 align_normalize/ema），
解析 EMA run run.log 中各 step 的 parts，计算每项加权贡献。"""
import torch, re, sys

# 拿权重（同系列 3b scratch checkpoint 的 cfg）
ck = torch.load("/root/autodl-tmp/jepa_autodl/runs/jepa_scratch_pairalign.pt",
                map_location="cpu", weights_only=False)
cfg = ck["cfg"]
WEIGHT_KEYS = [
    "jepa_weight","recon_weight","cross_weight","align_weight",
    "var_weight","cov_weight",
    "align_var_weight","align_cov_weight","align_gauss_weight","align_ema_weight",
    "uniformity_weight","readout_unif_weight","pair_readout_align_weight",
    "gram_anchor_weight","cls_readout_weight","rho_rate_weight","cross_mask_weight",
    "psi_readout_weight","psi_stop_weight","psi_var_weight","psi_h_var_weight",
    "psi_h_cov_weight","psi_pooled_var_weight","psi_pooled_cov_weight",
    "token_rank_weight","flow_weight","flow_cond_weight","score_dsm_weight","score_anchor_weight",
]
print("=== cfg 权重（EMA run 实际用 align_ema_weight=10, align_normalize=true）===")
w = {}
for k in WEIGHT_KEYS:
    v = cfg.get(k)
    w[k] = v
    if v is not None and v != 0:
        print(f"  {k:28s} = {v}")
# EMA run 实际覆盖
w["align_ema_weight"] = 10.0
w["align_normalize"] = True

# 解析 EMA run run.log
log = open("/root/tf-logs/jepa_scratch_ema/run.log").read()
# 匹配 step 行: step  N | loss X | k=v ... | p_anchor=.. stage=..
pat = re.compile(r"step\s+(\d+)\s+\|\s+loss\s+([\d.]+)\s+\|\s+(.*?)\s+\|\s+p_anchor")
rows = []
for m in pat.finditer(log):
    step = int(m.group(1)); total = float(m.group(2)); body = m.group(3)
    parts = dict(re.findall(r"(\w+)=([-\d.eE+]+)", body))
    parts = {k: float(v) for k, v in parts.items()}
    rows.append((step, total, parts))

print(f"\n=== EMA run 解析到 {len(rows)} 个 step 行 ===")
for step, total, parts in rows:
    print(f"\n--- step {step}: 总 loss={total:.4f} ---")
    # 计算已知加权贡献
    contrib = {}
    # 对齐主项 align（parts 里的 align 是子项和? 实际 align = align loss 主体）
    # 按 losses.py 组装公式逐项算
    def add(name, weight_key, part_key, gate=1.0):
        wk = w.get(weight_key)
        if wk is None or part_key not in parts:
            return
        c = float(wk) * parts[part_key] * gate
        contrib[name] = (c, wk, parts[part_key])
    add("jepa","jepa_weight","jepa")
    add("recon","recon_weight","recon_img")  # 近似用 recon_img+recon_txt
    add("cross","cross_weight","cross_img")
    # align 主体: parts["align"] 是 align loss 值, 乘 align_w (warmup 后≈align_weight)
    aw = parts.get("align")
    if aw is not None:
        # align_w 实际值在 stats 里; 这里用 cfg.align_weight 近似(step50 warmup 已过)
        contrib["align_main"] = (w.get("align_weight",0)*aw, w.get("align_weight"), aw)
    add("var","var_weight","var")
    add("cov","cov_weight","cov")
    add("align_var","align_var_weight","align_var")
    add("align_cov","align_cov_weight","align_cov")
    add("align_gauss","align_gauss_weight","align_gauss")
    add("align_ema_var","align_ema_weight","align_ema_var")
    add("align_unif","uniformity_weight","align_unif")
    add("readout_unif","readout_unif_weight","readout_unif")
    add("pair_readout_align","pair_readout_align_weight","pair_readout_align")
    add("gram_anchor","gram_anchor_weight","gram_anchor")
    add("cls_readout","cls_readout_weight","cls_readout")
    add("token_rank","token_rank_weight","token_rank")
    add("score_dsm","score_dsm_weight","score_dsm")
    # psi 系列 S1 门控可能非全 1, 仅作参考
    for pk in ["psi_readout","psi_stop","psi_var","psi_h_var","psi_pooled_var","psi_pooled_cov"]:
        add(pk, pk+"_weight", pk)
    # 排序输出
    sorted_c = sorted(contrib.items(), key=lambda x: -abs(x[1][0]))
    s = 0.0
    print(f"  {'项':22s} {'weight':>8s} {'raw':>8s} {'加权贡献':>10s} {'占比':>7s}")
    for name,(c,wk,raw) in sorted_c:
        s += c
        pct = 100*c/total if total else 0
        print(f"  {name:22s} {wk:8.3f} {raw:8.4f} {c:10.4f} {pct:6.1f}%")
    print(f"  {'已拆解合计':22s} {'':>8s} {'':>8s} {s:10.4f} {100*s/total:6.1f}%")
    print(f"  align_ema_var 单独贡献 = {w['align_ema_weight']} * {parts.get('align_ema_var',0):.4f} = {w['align_ema_weight']*parts.get('align_ema_var',0):.4f}  (占总 loss {100*w['align_ema_weight']*parts.get('align_ema_var',0)/total:.1f}%)")
print("\n[done]")
