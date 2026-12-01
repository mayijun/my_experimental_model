"""分析 jepa_scratch_fix2b 从零训练的 TF 标量：归因 loss_ema 回升 + 汇总塌缩指标。
纯只读诊断，不修改任何状态。用法：python dev/analyze_scratch_log.py [logdir]
"""
import sys
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from model.config import build_config

LOGDIR = sys.argv[1] if len(sys.argv) > 1 else "/root/tf-logs/jepa_scratch_fix2b"
ea = EventAccumulator(LOGDIR, size_guidance={"scalars": 0})
ea.Reload()

cfg = build_config("3b", image_size=256)
cfg.token_rank_weight = 0.05
cfg.psi_pooled_var_weight = 0.5
cfg.psi_pooled_cov_weight = 0.1


def ema(tag):
    s = ea.Scalars(tag)
    return {x.step: x.value for x in s}


def raw(tag):
    s = ea.Scalars(tag)
    return {x.step: x.value for x in s}


steps = sorted(ema("train/loss_ema"))
loss = ema("train/loss_ema")
i_min = int(np.argmin([loss[s] for s in steps]))
s_lo, s_hi = steps[i_min], steps[-1]
print("=" * 70)
print("LOG:", LOGDIR)
print("steps covered:", steps[0], "->", steps[-1], "(%d points)" % len(steps))
print("loss_ema: min=%.3f@s%d -> latest=%.3f@s%d  delta=%+.3f" % (
    loss[s_lo], s_lo, loss[s_hi], s_hi, loss[s_hi] - loss[s_lo]))
print("=" * 70)

weights = {
    "jepa": cfg.jepa_weight,
    "recon_img": cfg.recon_weight, "recon_txt": cfg.recon_weight,
    "cross_img": cfg.cross_weight, "cross_txt": cfg.cross_weight,
    "cross_pred": cfg.cross_weight,
    "align": cfg.align_weight,
    "var": cfg.var_weight, "cov": cfg.cov_weight,
    "align_var": cfg.align_var_weight, "align_cov": cfg.align_cov_weight,
    "align_gauss": cfg.align_gauss_weight, "align_unif": cfg.uniformity_weight,
    "gram_anchor": cfg.gram_anchor_weight,
    "cls_readout": cfg.cls_readout_weight,
    "psi_readout": cfg.psi_readout_weight, "psi_var": cfg.psi_var_weight,
    "psi_h_var": cfg.psi_h_var_weight, "psi_h_cov": cfg.psi_h_cov_weight,
    "psi_pooled_var": cfg.psi_pooled_var_weight,
    "psi_pooled_cov": cfg.psi_pooled_cov_weight,
    "token_rank": cfg.token_rank_weight,
    "psi_stop": cfg.psi_stop_weight,
    "score_dsm": cfg.score_dsm_weight,
}

print()
print("Loss-ema 回升归因（s%d -> s%d），按 |delta*weight| 降序：" % (s_lo, s_hi))
print("%-16s %7s %9s %9s %9s %9s" % ("term", "w", "@slo", "@shi", "d(raw)", "d(w)"))
rows = []
for t, w in weights.items():
    e = ema("train/%s_ema" % t)
    if s_lo not in e or s_hi not in e:
        continue
    a, b = e[s_lo], e[s_hi]
    rows.append((t, w, a, b, b - a, (b - a) * w))
rows.sort(key=lambda r: -abs(r[5]))
for t, w, a, b, dr, dw in rows:
    print("%-16s %7.3f %9.3f %9.3f %+9.3f %+9.4f" % (t, w, a, b, dr, dw))
print("sum(delta*w) = %+.3f  (PAC mscale 对 img/txt 再 x~0.5，故量级为真实变化上界)" %
      sum(r[5] for r in rows))

print()
print("=" * 70)
print("塌缩/健康关键指标（EMA，首/末/极值）：")
key = [
    "jepa", "cross_pred", "readout_cos_img", "ema_l2",
    "align_gauss", "align_std", "align_var",
    "token_ipr_img", "token_ipr_img_raw_b2", "token_ipr_txt", "token_rank",
    "var", "psi_pooled_var", "psi_h_var",
    "z_std_img", "z_std_txt", "pooled_std_img", "pooled_std_txt",
    "grad_norm", "txt_acc", "p_anchor", "cross_mask_ratio", "stage",
    "loss", "step_time_ms", "gpu_mem_gb",
]
for t in key:
    tag = "train/%s_ema" % t
    if tag not in ea.Tags()["scalars"]:
        tag = "train/%s" % t
    s = ea.Scalars(tag)
    if not s:
        print("%-22s (no data)" % t)
        continue
    vals = [x.value for x in s]
    print("%-22s s%d=%.4f -> s%d=%.4f | min=%.4f@s%d max=%.4f@s%d" % (
        t, s[0].step, vals[0], s[-1].step, vals[-1],
        min(vals), s[int(np.argmin(vals))].step,
        max(vals), s[int(np.argmax(vals))].step))
