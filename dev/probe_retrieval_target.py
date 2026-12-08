#!/usr/bin/env python3
"""Paired pooled retrieval and online/target spectrum probe (general ckpt CLI).

Usage:
  python dev/probe_retrieval_target.py CKPT MANIFEST --output out.json

Read-only descriptive metrics; pooled cosine retrieval is not a training
objective and does not prove token-level semantic correspondence. The last
batch spectrum is only one image/text pair and must not be read as a held-out
aggregate covariance estimate.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from model.encoder import masked_token_mean  # noqa: E402
from dev.common.ckpt import build_model  # noqa: E402


def spectrum(z, valid=None):
    rows = z.reshape(-1, z.size(-1)) if valid is None else z[valid]
    return spectrum_rows(rows)


def pooled_cosine_retrieval(imgs, txts):
    """Mean-pooled, normalized cosine retrieval for matched sample lists."""
    if len(imgs) != len(txts) or len(imgs) < 2:
        return {"n": len(imgs), "top1": None}
    si = torch.stack(imgs).float()
    st = torch.stack(txts).float()
    si = F.normalize(si, dim=1)
    st = F.normalize(st, dim=1)
    sim = si @ st.t()
    labels = torch.arange(len(si))
    own = sim.diag()
    other = (sim.sum(1) - own) / (len(si) - 1)
    return {
        "n": len(si),
        "i2t_top1": float((sim.argmax(1) == labels).float().mean()),
        "t2i_top1": float((sim.argmax(0) == labels).float().mean()),
        "own_cos_mean": float(own.mean()),
        "other_cos_mean": float(other.mean()),
        "own_minus_other": float((own - other).mean()),
        "own_rank_mean": float((sim > own[:, None]).sum(1).float().mean()),
    }


def capture_encoder_layers(encoder, enabled=True):
    """Capture frontend/head/core outputs for one encoder forward.

    Hooks must be installed separately for image and text. With a shared trunk,
    registering both modalities at once would invoke both closures for either
    forward; a shared output could then be filed under the wrong modality.
    """
    from contextlib import contextmanager

    @contextmanager
    def _capture():
        store = {}
        handles = []
        if enabled:
            def save_hook(name):
                def hook(_module, _inputs, output):
                    store[name] = output
                return hook
            handles.append(encoder.frontend.norm.register_forward_hook(
                save_hook("frontend_norm")))
            handles.append(encoder.head.register_forward_hook(save_hook("head")))
            for block_index, block in enumerate(encoder.core.blocks):
                handles.append(block.register_forward_hook(
                    save_hook(f"core_block{block_index}")))
            handles.append(encoder.core.norm.register_forward_hook(save_hook("z")))
        try:
            yield store
        finally:
            for handle in handles:
                handle.remove()

    return _capture()


def append_layer_pools(layer_pools, mod_name, store, valid):
    for layer_name, value in store.items():
        pooled = masked_token_mean(value, valid)[0]
        layer_pools.setdefault(f"{mod_name}:{layer_name}", []).append(
            F.normalize(pooled.float(), dim=0).cpu())


def spectrum_rows(rows):
    x = rows.float()
    if x.ndim != 2:
        raise ValueError(f"expected [N,d] rows, got {tuple(x.shape)}")
    x = x - x.mean(0, keepdim=True)
    n = x.size(0)
    if n < 2:
        return {"n": int(n)}
    c = x.t() @ x / n
    ev = torch.linalg.eigvalsh(c).clamp_min(0).flip(0)
    total = ev.sum().clamp_min(1e-12)
    p = ev / total
    pr = total.square() / ev.square().sum().clamp_min(1e-12)
    std = c.diagonal().clamp_min(0).sqrt()
    return {"n": int(n), "top1": float(p[0]), "pr": float(pr),
            "rank99": int((ev.cumsum(0) < 0.99 * total).sum() + 1),
            "std_med": float(std.median()),
            "dead_below_0.02_fraction": float((std < 0.02).float().mean())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--seed", type=int, default=123,
                    help="仅影响部分数据流；shuffle_buffer=0 的 eval 顺序可能不变，独立窗口请用 --skip")
    ap.add_argument("--split", choices=["eval", "train"], default="eval",
                    help="评测数据流；train 仅作拟合诊断，不得当作 held-out 泛化")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--shuffle-buffer", type=int, default=0)
    ap.add_argument("--spectrum-samples", type=int, default=0,
                    help="累积前 N 个样本的有效 token 行计算聚合谱；0=只保留旧最后一对")
    ap.add_argument("--include-anchor-spectrum", action="store_true",
                    help="同时测量冻结 anchor 的同输入干净 token 谱；无 anchor 时记录 unavailable")
    ap.add_argument("--layer-retrieval", action="store_true",
                    help="额外捕获 online frontend.norm/head/每个 core block/Z 的同批 pooled 检索；仅描述共同 d 维接口")
    ap.add_argument("--output", required=True)
    ap.add_argument("--features-output", default=None,
                    help="可选保存未归一化 online/target pooled 与 NP 投影特征，供离线中心化/子空间诊断")
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA；该探针按 bf16 加载 checkpoint")
    device = torch.device("cuda")
    from dev.common.ckpt import load_blob
    blob = load_blob(a.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(dtype=torch.bfloat16)
    pad_id = tok.pad_id
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    gen = mixture_iterator(man[a.split], tok, pad_id, cfg.text_len, cfg.image_size,
                          seed=a.seed, shuffle_buffer=a.shuffle_buffer,
                          include_source=True, augment=False)
    for _ in range(a.skip):
        next(gen)
    zi, zt, ti, tt, sources = [], [], [], [], []
    npi, npt, nati, natt = [], [], [], []
    raw_features = {"online_image": [], "online_text": [],
                    "target_image": [], "target_text": [],
                    "native_projected_image": [], "native_projected_text": []}
    native_teachers_available = (
        getattr(model, "native_pool_image", None) is not None
        and getattr(model, "native_pool_text", None) is not None)
    if native_teachers_available:
        model.native_pool_image.float()
        model.native_pool_text.float()
    for name, buffer in model.named_buffers():
        if name.startswith("np_") and buffer.is_floating_point():
            buffer.float()
    layer_pools = {}
    oi = vi = ot = vt = yi = yvi = yt = yvt = None
    spectrum_rows_collected = {"image_online": [], "text_online": [],
                               "image_target": [], "text_target": [],
                               "image_anchor": [], "text_anchor": []}
    with torch.no_grad():
        for sample_index in range(a.samples):
            img, ids, source = next(gen)
            img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            with capture_encoder_layers(model.image_online, a.layer_retrieval) as image_store:
                oi, vi = model.image_online(img)
            if a.layer_retrieval:
                append_layer_pools(layer_pools, "image", image_store, vi)
            with capture_encoder_layers(model.text_online, a.layer_retrieval) as text_store:
                ot, vt = model.text_online(ids, pad_id=pad_id)
            if a.layer_retrieval:
                append_layer_pools(layer_pools, "text", text_store, vt)
            yi, yvi = model.image_target(img)
            yt, yvt = model.text_target(ids, pad_id=pad_id)
            ai = ati = av = atv = None
            if a.include_anchor_spectrum:
                if getattr(model, "anchor_image", None) is not None:
                    ai, av = model.anchor_image(img)
                    ati, atv = model.anchor_text(ids, pad_id=pad_id)
            if sample_index < a.spectrum_samples:
                pairs = [("image_online", oi, vi), ("text_online", ot, vt),
                         ("image_target", yi, yvi), ("text_target", yt, yvt)]
                if ai is not None:
                    pairs.extend([("image_anchor", ai, av), ("text_anchor", ati, atv)])
                for name, z, valid_mask in pairs:
                    spectrum_rows_collected[name].append(z[valid_mask].detach().float().cpu())
            pool_i = masked_token_mean(oi, vi)
            pool_t = masked_token_mean(ot, vt)
            raw_features["online_image"].append(pool_i[0].float().cpu())
            raw_features["online_text"].append(pool_t[0].float().cpu())
            zi.append(F.normalize(pool_i[0].float(), dim=0).cpu())
            zt.append(F.normalize(pool_t[0].float(), dim=0).cpu())
            if native_teachers_available:
                proj_i = model.native_pool_image(pool_i.float())[0]
                proj_t = model.native_pool_text(pool_t.float())[0]
                raw_features["native_projected_image"].append(proj_i.float().cpu())
                raw_features["native_projected_text"].append(proj_t.float().cpu())
                npi.append(F.normalize(proj_i, dim=0).cpu())
                npt.append(F.normalize(proj_t, dim=0).cpu())
            target_pool_i = masked_token_mean(yi, yvi)
            target_pool_t = masked_token_mean(yt, yvt)
            raw_features["target_image"].append(target_pool_i[0].float().cpu())
            raw_features["target_text"].append(target_pool_t[0].float().cpu())
            ti.append(F.normalize(target_pool_i[0].float(), dim=0).cpu())
            tt.append(F.normalize(target_pool_t[0].float(), dim=0).cpu())
            sources.append(source)
    out = {"ckpt": a.ckpt, "samples": len(zi), "seed": a.seed, "split": a.split,
           "skip": a.skip, "shuffle_buffer": a.shuffle_buffer,
           "augment": False, "sources": sorted(set(sources))}
    for name, imgs, txts in (("online", zi, zt), ("target", ti, tt)):
        si = torch.stack(imgs)
        st = torch.stack(txts)
        sim = si @ st.t()
        labels = torch.arange(len(si))
        i2t = (sim.argmax(1) == labels).float().mean().item()
        t2i = (sim.argmax(0) == labels).float().mean().item()
        own = sim.diag()
        other = (sim.sum(1) - own) / (len(si) - 1)
        out[name] = {"i2t_top1": i2t, "t2i_top1": t2i,
                     "own_cos_mean": float(own.mean()),
                     "other_cos_mean": float(other.mean()),
                     "own_minus_other": float((own - other).mean()),
                     "own_rank_mean": float((sim > own[:, None]).sum(1).float().mean())}
    if native_teachers_available:
        out["native_pool_projected_online"] = pooled_cosine_retrieval(npi, npt)
        residual_metrics = {}
        for mod in ("image", "text"):
            initialized = getattr(model, f"np_mean_initialized_{mod}", None)
            if initialized is None or not bool(initialized.item()):
                continue
            z_rows = torch.stack(raw_features["online_" + mod])
            p_rows = torch.stack(raw_features["native_projected_" + mod])
            z_mean = getattr(model, f"np_z_mean_{mod}").cpu()
            p_mean = getattr(model, f"np_proj_mean_{mod}").cpu()
            residual_metrics[mod] = {
                "z_residual_rms": float((z_rows - z_mean).square().mean().sqrt()),
                "proj_residual_rms": float((p_rows - p_mean).square().mean().sqrt()),
            }
        if len(residual_metrics) == 2:
            zi_r = F.normalize(torch.stack(raw_features["online_image"])
                               - model.np_z_mean_image.cpu(), dim=1)
            zt_r = F.normalize(torch.stack(raw_features["online_text"])
                               - model.np_z_mean_text.cpu(), dim=1)
            pi_r = F.normalize(torch.stack(raw_features["native_projected_image"])
                               - model.np_proj_mean_image.cpu(), dim=1)
            pt_r = F.normalize(torch.stack(raw_features["native_projected_text"])
                               - model.np_proj_mean_text.cpu(), dim=1)
            out["checkpoint_mean_residual_online_z"] = pooled_cosine_retrieval(
                list(zi_r), list(zt_r))
            out["checkpoint_mean_residual_projected"] = pooled_cosine_retrieval(
                list(pi_r), list(pt_r))
            out["checkpoint_mean_residual_rms"] = residual_metrics
    # One masked mean per sequence: unlike spectrum_aggregate's pooled token
    # rows, this is the cross-sample geometry relevant to pooled retrieval.
    out["sequence_mean_spectrum"] = {
        name: spectrum_rows(torch.stack(raw_features[name]))
        for name in ("online_image", "online_text", "target_image", "target_text")
        if raw_features[name]}
    if a.layer_retrieval:
        image_layers = {k.split(":", 1)[1]: v for k, v in layer_pools.items()
                        if k.startswith("image:")}
        text_layers = {k.split(":", 1)[1]: v for k, v in layer_pools.items()
                        if k.startswith("text:")}
        out["layer_pooled_retrieval"] = {
            name: pooled_cosine_retrieval(image_layers[name], text_layers[name])
            for name in image_layers if name in text_layers}
    out["spectrum_last_batch"] = {
        "image_online": spectrum(oi, vi), "text_online": spectrum(ot, vt),
        "image_target": spectrum(yi, yvi), "text_target": spectrum(yt, yvt)}
    if a.spectrum_samples > 0:
        out["spectrum_aggregate"] = {
            name: spectrum_rows(torch.cat(rows, dim=0)) if rows else {"n": 0}
            for name, rows in spectrum_rows_collected.items()}
        out["spectrum_aggregate_samples"] = min(a.spectrum_samples, a.samples)
        if a.include_anchor_spectrum and ai is None:
            out["anchor_spectrum_status"] = "unavailable: no frozen anchor in checkpoint/model"
    out["boundary"] = (
        "Pooled masked-mean cosine retrieval; optional layer pools use each "
        "layer's own valid-token masked mean and the same image/text sample indices; "
        "last-pair spectrum and optional "
        "aggregate token-row covariance are descriptive only, not token "
        "correspondence, mutual information, independent-sample covariance, "
        "or semantic proof.")
    if a.features_output:
        torch.save({k: torch.stack(v) if v else torch.empty(0)
                    for k, v in raw_features.items()} | {
            "ckpt": a.ckpt, "split": a.split, "skip": a.skip,
            "seed": a.seed, "shuffle_buffer": a.shuffle_buffer,
            "boundary": "未归一化 pooled 特征；仅本窗口，中心化/子空间结论需独立参考集。",
        }, a.features_output)
    Path(a.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
