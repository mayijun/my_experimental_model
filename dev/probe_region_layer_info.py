#!/usr/bin/env python3
"""C166: native/proj/frontend/head/Z region-information and reader audit.

Two complementary evidence chains use the same official Flickr30k Entities
phrases and box mappings:

1. Ridge learnability: fit each visual layer's positive-region pooled feature
   to the clean phrase text-Z mean on train images; evaluate on held-out val
   windows with R2/cosine and same-image student-Z box ranking.
2. Frozen reader intervention: phrase-only-mask queries, fixed full-image
   other candidates, and own-source replacements at student Z/head, mapped
   native, ridge-predicted vectors, and a clean answer-text-Z positive control.

No training of the checkpoint, no M-bar/EMA updates, no checkpoint output.
Ridge is descriptive linear readout, not an information-theoretic upper bound.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import image_transform  # noqa: E402
from dev.probe_crossmodal_ridge import fit_ridge  # noqa: E402
from dev.probe_phrase_box_oracle import (  # noqa: E402
    bootstrap_image_ci,
    choose_random_patches,
    choose_wrong_box,
    make_query_ids,
    rank_from_other_ce,
)
from dev.probe_region_phrase import (  # noqa: E402
    box_patch_indices,
    phrase_token_indices,
    rank_by_scores,
    read_annotations,
    read_sentences_official,
    summarize_rank,
)
from inference.run import load_checkpoint  # noqa: E402
from training.losses import maybe_autocast  # noqa: E402

LAYERS = ("native", "proj", "frontend", "head", "z")


def union_indices(boxes, positive_indices):
    return sorted({p for i in positive_indices for p in boxes[i]["patch_indices"]})


def as_token_matrix(value):
    """Normalize [1,N,d] hook output to [N,d]; never drop a token row."""
    if value.ndim == 3 and value.shape[0] == 1:
        value = value[0]
    if value.ndim != 2:
        raise ValueError(f"expected token matrix or singleton batch, got {tuple(value.shape)}")
    return value


def pooled(features, indices):
    return features[torch.as_tensor(indices, dtype=torch.long)].mean(0).double()


def candidate_cosine(pred, candidates):
    """One predicted [d] vector against [K,d] box features, returning [K]."""
    if pred.ndim != 1 or candidates.ndim != 2 or pred.numel() != candidates.size(1):
        raise ValueError(f"bad cosine shapes {tuple(pred.shape)} / {tuple(candidates.shape)}")
    return F.cosine_similarity(pred.float().unsqueeze(0), candidates.float(), dim=1)


def phrase_target_labels(clean_ids, query_ids, positions, mask_id):
    """Labels always come from clean IDs; every target query slot is masked."""
    index = torch.as_tensor(positions, dtype=torch.long, device=clean_ids.device)
    if clean_ids.shape != query_ids.shape or clean_ids.ndim != 2 or clean_ids.size(0) != 1:
        raise ValueError("clean/query IDs must be matching singleton-batch matrices")
    if index.numel() == 0 or bool((index < 0).any()) or bool((index >= clean_ids.size(1)).any()):
        raise ValueError("empty or out-of-range phrase positions")
    if not bool((query_ids[0, index] == mask_id).all()):
        raise ValueError("phrase positions were not masked in query")
    labels = clean_ids[0, index]
    if not bool((labels != mask_id).all()):
        raise ValueError("clean phrase labels unexpectedly contain mask_id")
    return labels


def per_phrase_squared_error(pred, target):
    return (pred.double() - target.double()).square().sum(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("entities_root")
    ap.add_argument("images_root")
    ap.add_argument("--train-images", type=int, default=128)
    ap.add_argument("--eval-images", type=int, default=32)
    ap.add_argument("--eval-skips", default="0,32")
    ap.add_argument("--limit-images", type=int, default=0,
                    help="optional cap for both train and each eval split (preflight)")
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--candidate-batch", type=int, default=4,
                    help="deprecated: reader scoring is intentionally B=1 for "
                         "comparable attention kernels; recorded as requested only")
    ap.add_argument("--skip-reader", action="store_true",
                    help="only run ridge learnability (for CPU-less feature audit)")
    ap.add_argument("--features-output", default=None)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    if a.lam <= 0 or a.train_images < 2 or a.eval_images < 2:
        raise SystemExit("lam>0 and at least two train/eval images required")
    device = torch.device("cuda")
    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    step = blob.get("step")
    del blob
    model, cfg, tok = load_checkpoint(a.ckpt, device)
    model.eval()
    if cfg.image_frontend != "siglip2":
        raise SystemExit("this native-layer audit currently requires image_frontend=siglip2")
    model.text_decoder.float()
    pad_id, mask_id = tok.pad_id, tok.mask_id
    image_size = int(cfg.image_size)
    patch_size = 16 if cfg.image_frontend == "siglip2" else int(cfg.vision_patch)
    grid = image_size // patch_size
    if grid * grid != int(cfg.n_patches):
        raise ValueError("patch grid does not match cfg.n_patches")
    root = Path(a.entities_root)
    counts = Counter()

    def ids_for(split, limit, skip=0):
        ids = [x.strip() for x in (root / f"{split}.txt").read_text().splitlines() if x.strip()]
        end = skip + limit
        if a.limit_images > 0:
            end = min(end, skip + a.limit_images)
        return ids[skip:end]

    def collect_image(image_id, image_order, skip=0):
        path = Path(a.images_root) / f"{image_id}.jpg"
        if not path.exists():
            path = Path(a.images_root) / image_id
        if not path.exists():
            counts["missing_image"] += 1
            return None
        anno = read_annotations(root / "Annotations" / f"{image_id}.xml")
        sentences = read_sentences_official(root / "Sentences" / f"{image_id}.txt")
        if not sentences:
            counts["missing_sentence"] += 1
            return None
        with Image.open(path) as pil:
            width, height = pil.size
            image = image_transform(pil, image_size, train=False).unsqueeze(0).to(
                device=device, dtype=torch.bfloat16)
        store = {}

        def hook(name):
            def fn(_m, _i, output):
                value = output.last_hidden_state if hasattr(output, "last_hidden_state") else output
                if isinstance(value, tuple):
                    value = value[0]
                store[name] = value[0].detach()
            return fn

        enc = model.image_online
        handles = [
            enc.patch_embed.vision.register_forward_hook(hook("native")),
            enc.patch_embed.proj.register_forward_hook(hook("proj")),
            enc.frontend.register_forward_hook(hook("frontend")),
            enc.head.register_forward_hook(hook("head")),
        ]
        with torch.no_grad(), maybe_autocast(device):
            z, valid = enc(image)
        for h in handles:
            h.remove()
        with torch.no_grad(), maybe_autocast(device):
            native_head = enc.head(enc.patch_embed.proj(
                store["native"].unsqueeze(0).to(device)))
        store["native_head"] = as_token_matrix(native_head).detach()
        store["z"] = z[0].detach()
        if set(store) != set(LAYERS) | {"native_head"}:
            raise RuntimeError(f"missing image layers: {set(LAYERS)-set(store)}")
        vision = getattr(enc.patch_embed, "vision", None)
        native_width = (int(vision.config.hidden_size) if vision is not None
                        else store["native"].shape[1])
        expected_widths = {"native": native_width, "proj": cfg.hidden_dim,
                           "frontend": cfg.hidden_dim, "head": cfg.dim,
                           "z": cfg.dim, "native_head": cfg.dim}
        for name, value in store.items():
            if value.ndim != 2 or value.shape[1] != expected_widths[name]:
                raise RuntimeError(
                    f"bad {name} feature shape {tuple(value.shape)}; "
                    f"expected [N,{expected_widths[name]}]")
            if value.shape[0] != grid * grid:
                raise RuntimeError(
                    f"{name} has {value.shape[0]} patches, expected {grid * grid}")
        boxes = []
        for chain_id, chain_boxes in anno["boxes"].items():
            for box in chain_boxes:
                patches = box_patch_indices(box, width, height, image_size, patch_size)
                if not patches:
                    counts["invalid_box"] += 1
                    continue
                boxes.append({"chain_id": str(chain_id), "box": box,
                              "patch_indices": sorted(set(patches))})
        if not boxes:
            counts["no_boxes"] += 1
        sentence = sentences[0]
        encoded = tok.tok(sentence["sentence"], add_special_tokens=True,
                          return_offsets_mapping=True)
        raw_ids = encoded["input_ids"][:cfg.text_len]
        ids = torch.full((1, cfg.text_len), pad_id, dtype=torch.long, device=device)
        ids[0, :len(raw_ids)] = torch.tensor(raw_ids, device=device)
        valid_text = ids != pad_id
        with torch.no_grad(), maybe_autocast(device):
            text_z, text_valid = model.text_online(ids, pad_id=pad_id)
        phrases = []
        for occurrence, phrase in enumerate(sentence["phrases"]):
            chain_id = str(phrase["phrase_id"])
            positives = [i for i, box in enumerate(boxes) if box["chain_id"] == chain_id]
            if not positives:
                counts["skip_no_box_chain"] += 1
                continue
            positions = phrase_token_indices(
                sentence["sentence"], phrase["first_word_index"], phrase["phrase"],
                encoded["offset_mapping"], cfg.text_len)
            if not positions:
                counts["skip_token_span"] += 1
                continue
            pos_union = union_indices(boxes, positives)
            rng = random.Random(a.seed + 100000 * skip + 1000 * image_order + occurrence)
            wrong = choose_wrong_box(boxes, positives, len(pos_union))
            phrases.append({
                "phrase": phrase["phrase"], "chain_id": chain_id,
                "occurrence_index": occurrence, "token_positions": positions,
                "positive_indices": positives, "gt_patches": pos_union,
                "random_patches": choose_random_patches(grid * grid, len(pos_union), rng),
                "wrong_box_index": wrong,
                "answer_z": text_z[0, positions].detach().float().cpu(),
                "target_z": text_z[0, positions].mean(0).float().cpu(),
                "masked_ids": make_query_ids(ids, valid_text, positions, mask_id,
                                             "phrase_masked")[0].cpu(),
            })
            counts["phrases"] += 1
        sample = {
            "image_id": image_id, "image_order": image_order, "boxes": boxes,
            "phrases": phrases, "has_query_phrases": bool(phrases),
            "ids": ids.cpu(), "valid_text": valid_text.cpu(),
            "text_z": text_z[0].detach().float().cpu(),
            "text_valid": text_valid[0].cpu(),
            "image_valid": valid[0].cpu(),
            "features": {name: value.float().cpu() for name, value in store.items()},
        }
        counts["images"] += 1
        print("COLLECT", image_id, "boxes", len(boxes), "phrases", len(phrases), flush=True)
        return sample

    train = [x for x in (collect_image(i, n) for n, i in enumerate(
        ids_for("train", a.train_images))) if x is not None]
    eval_windows = {}
    for skip in [int(x) for x in a.eval_skips.split(",") if x.strip()]:
        eval_windows[skip] = [x for x in (
            collect_image(i, n, skip=skip) for n, i in enumerate(
                ids_for("val", a.eval_images, skip))) if x is not None]
    if len(train) < 2 or any(len(v) < 2 for v in eval_windows.values()):
        raise RuntimeError("insufficient train/eval images for ridge")

    def xy_rows(data, layer):
        xs, ys, meta = [], [], []
        for sample in data:
            feat = sample["features"][layer]
            for phrase in sample["phrases"]:
                xs.append(pooled(feat, phrase["gt_patches"]))
                ys.append(phrase["target_z"].double())
                meta.append((sample, phrase))
        return torch.stack(xs), torch.stack(ys), meta

    ridge_results = {}
    ridges = {}
    for layer in LAYERS:
        x_train, y_train, train_meta = xy_rows(train, layer)
        ridge = fit_ridge(x_train, y_train, a.lam)
        ridges[layer] = ridge
        train_pred = ridge.predict(x_train)
        train_mse = per_phrase_squared_error(train_pred, y_train)
        train_target_ss = (y_train - y_train.mean(0)).square().sum().clamp_min(1e-12)
        result = {
            "dim": int(x_train.size(1)), "n_train_phrases": len(x_train),
            "train_global_r2": float(1 - train_mse.sum() / train_target_ss),
            "train_target_mean_norm": float(ridge.y_mean.norm()),
            "windows": {},
        }
        perm = torch.Generator().manual_seed(a.seed + 16601)
        permutation = torch.randperm(len(x_train), generator=perm)
        perm_ridge = fit_ridge(x_train[permutation], y_train, a.lam)
        for skip, data in eval_windows.items():
            xe, ye, meta = xy_rows(data, layer)
            pred = ridge.predict(xe)
            perm_pred = perm_ridge.predict(xe)
            mean_pred = ridge.y_mean.unsqueeze(0).expand_as(ye)
            xr = torch.stack([
                pooled(sample["features"][layer], phrase["random_patches"])
                for sample, phrase in meta])
            random_pred = ridge.predict(xr)
            random_mse = per_phrase_squared_error(random_pred, ye)
            wrong_indices = [i for i, (_sample, phrase) in enumerate(meta)
                             if phrase["wrong_box_index"] is not None]
            wrong_mse = None
            wrong_pred = None
            if wrong_indices:
                xw = torch.stack([
                    pooled(meta[i][0]["features"][layer],
                           meta[i][0]["boxes"][meta[i][1]["wrong_box_index"]]["patch_indices"])
                    for i in wrong_indices])
                wrong_pred = ridge.predict(xw)
                wrong_mse = per_phrase_squared_error(wrong_pred, ye[wrong_indices])
            mse = per_phrase_squared_error(pred, ye)
            perm_mse = per_phrase_squared_error(perm_pred, ye)
            mean_mse = per_phrase_squared_error(mean_pred, ye)
            eval_target_ss = (ye - ridge.y_mean).square().sum().clamp_min(1e-12)
            centered_pred = pred.double() - ridge.y_mean
            centered_target = ye - ridge.y_mean
            wrong_sse_by_index = ({i: float(wrong_mse[j])
                                   for j, i in enumerate(wrong_indices)}
                                  if wrong_mse is not None else {})
            records, perm_records = [], []
            by_sample = defaultdict(list)
            for sample, phrase in meta:
                by_sample[sample["image_id"]].append((sample, phrase))
            for sample, phrase in meta:
                candidates = [pooled(sample["features"]["z"], box["patch_indices"]).float()
                              for box in sample["boxes"]]
                ranks = rank_by_scores(candidate_cosine(
                    pred[len(records)], torch.stack(candidates)),
                    phrase["positive_indices"])
                records.append(ranks)
                perm_ranks = rank_by_scores(candidate_cosine(
                    perm_pred[len(perm_records)], torch.stack(candidates)),
                    phrase["positive_indices"])
                perm_records.append(perm_ranks)
            result["windows"][str(skip)] = {
                "n": len(meta),
                "global_r2_vs_train_mean": float(1 - mse.sum() / eval_target_ss),
                "mean_per_phrase_sse": float(mse.mean()),
                "perm_mean_per_phrase_sse": float(perm_mse.mean()),
                "train_mean_per_phrase_sse": float(mean_mse.mean()),
                "mse_over_train_mean": float(mse.sum() / mean_mse.sum().clamp_min(1e-12)),
                "mean_pred_target_cos": float(F.cosine_similarity(
                    pred.float(), ye.float(), dim=1).mean()),
                "centered_pred_target_cos": float(F.cosine_similarity(
                    centered_pred.float(), centered_target.float(), dim=1).mean()),
                "perm_pred_target_cos": float(F.cosine_similarity(
                    perm_pred.float(), ye.float(), dim=1).mean()),
                "train_mean_pred_target_cos": float(F.cosine_similarity(
                    mean_pred.float(), ye.float(), dim=1).mean()),
                "gt_minus_random_sse": float((mse - random_mse).mean()),
                "gt_minus_random_sse_ci95": bootstrap_image_ci(
                    [{"image_id": sample["image_id"], "diff": float(mse[i] - random_mse[i])}
                     for i, (sample, _phrase) in enumerate(meta)],
                    lambda r: r["diff"]),
                "gt_minus_wrong_sse": (float((mse[wrong_indices] - wrong_mse).mean())
                                       if wrong_mse is not None else None),
                "gt_minus_wrong_sse_ci95": (bootstrap_image_ci(
                    [{"image_id": meta[i][0]["image_id"],
                      "diff": float(mse[i] - wrong_mse[j])}
                     for j, i in enumerate(wrong_indices)], lambda r: r["diff"])
                    if wrong_mse is not None else None),
                "ridge_same_image_box_rank": summarize_rank(records),
                "trainperm_same_image_box_rank": summarize_rank(perm_records),
                "sse_records": [{"image_id": sample["image_id"],
                                 "phrase": phrase["phrase"],
                                 "chain_id": phrase["chain_id"],
                                 "occurrence_index": phrase["occurrence_index"],
                                 "token_positions": phrase["token_positions"],
                                 "sse": float(mse[i]),
                                 "random_sse": float(random_mse[i]),
                                 "wrong_sse": wrong_sse_by_index.get(i),
                                 "train_mean_sse": float(mean_mse[i]),
                                 "perm_sse": float(perm_mse[i]),
                                 "target_cos": float(F.cosine_similarity(
                                     pred[i].float(), ye[i].float(), dim=0)),
                                 "centered_target_cos": float(F.cosine_similarity(
                                     centered_pred[i].float(), centered_target[i].float(), dim=0)),
                                 "box_rank_zero_best": records[i]["best_rank"] - 1}
                                for i, (sample, phrase) in enumerate(meta)],
            }
        ridge_results[layer] = result
        print("RIDGE", layer, json.dumps({k: v for k, v in result.items()
                                          if k != "windows"}), flush=True)

    # Layer-transition paired MSE differences: positive means first layer worse.
    transitions = {}
    for first, second in (("native", "proj"), ("proj", "frontend"),
                          ("frontend", "head"), ("head", "z"), ("native", "z")):
        transitions[f"{first}_minus_{second}"] = {}
        for skip in eval_windows:
            a_rec = ridge_results[first]["windows"][str(skip)]["sse_records"]
            b_rec = ridge_results[second]["windows"][str(skip)]["sse_records"]
            assert [r["image_id"] for r in a_rec] == [r["image_id"] for r in b_rec]
            rows = [{"image_id": ra["image_id"], "diff": ra["sse"] - rb["sse"]}
                    for ra, rb in zip(a_rec, b_rec)]
            transitions[f"{first}_minus_{second}"][str(skip)] = {
                "mean_sse_difference": statistics.fmean(r["diff"] for r in rows),
                "ci95": bootstrap_image_ci(rows, lambda r: r["diff"]),
            }

    reader = {"status": "SKIPPED" if a.skip_reader else "RUNNING", "windows": {}}
    if not a.skip_reader:
        reader = {"status": "RUNNING", "windows": {}}

        def ce_at(query, source_z, source_valid, positions):
            if source_z.ndim != 3 or source_z.size(-1) != cfg.dim:
                raise ValueError(f"reader source must be [B,L,{cfg.dim}], "
                                 f"got {tuple(source_z.shape)}")
            q = query["q"].expand(source_z.size(0), -1, -1)
            qv = query["qv"].expand(source_z.size(0), -1)
            if source_valid is None:
                source_valid = torch.ones(source_z.shape[:2], dtype=torch.bool,
                                          device=source_z.device)
            with torch.no_grad(), maybe_autocast(device):
                read = model.txt_from_img(q, source_z, q_valid=qv,
                                          source_valid=source_valid)
            with torch.no_grad():
                hidden = model.text_decoder(read.float(), return_logits=False,
                                            valid=query["valid"])
                logits = model.text_decoder.head(hidden).float()
            labels = query["clean_ids"][0, positions]
            ce = F.cross_entropy(logits[0, positions], labels, reduction="none")
            return ce.mean().float().cpu()

        for skip, data in eval_windows.items():
            all_records = []
            if len(data) < 2:
                raise RuntimeError("reader requires at least two candidate source images")
            for source_index, query in enumerate(data):
                if not query["phrases"]:
                    continue
                query_index = source_index
                full_z = query["features"]["z"].to(device)
                full_valid = torch.ones(full_z.shape[:1], dtype=torch.bool, device=device)
                for phrase in query["phrases"]:
                    ids = phrase["masked_ids"].unsqueeze(0).to(device)
                    valid = ids != pad_id
                    with torch.no_grad(), maybe_autocast(device):
                        q, qv = model.text_online(ids, pad_id=pad_id)
                    clean_ids = query["ids"].to(device)
                    positions = phrase["token_positions"]
                    labels = phrase_target_labels(
                        clean_ids, ids, positions, mask_id)
                    positions = torch.as_tensor(positions, device=device)
                    qobj = {"q": q.detach(), "qv": qv, "clean_ids": clean_ids,
                            "valid": valid}
                    other_ce = []
                    own_full = None
                    for candidate_index, candidate in enumerate(data):
                        candidate_z = candidate["features"]["z"].unsqueeze(0).to(device)
                        candidate_valid = torch.ones(
                            candidate_z.shape[:2], dtype=torch.bool, device=device)
                        ce = ce_at(qobj, candidate_z, candidate_valid, positions)
                        if candidate_index == query_index:
                            own_full = float(ce)
                        else:
                            other_ce.append(float(ce))
                    if own_full is None or len(other_ce) != len(data) - 1:
                        raise RuntimeError("full candidate scoring incomplete")
                    conditions = {"full": own_full}
                    conditions["z_full_replay"] = float(ce_at(
                        qobj, full_z.unsqueeze(0), full_valid.unsqueeze(0), positions))
                    gt = phrase["gt_patches"]
                    random_patches = phrase["random_patches"]
                    wrong_i = phrase["wrong_box_index"]
                    wrong_patches = (query["boxes"][wrong_i]["patch_indices"]
                                     if wrong_i is not None else None)
                    region_sets = {"gt": gt, "random": random_patches}
                    if wrong_patches is not None:
                        region_sets["wrong"] = wrong_patches
                    donor = data[(source_index + 1) % len(data)]
                    for layer in ("z", "head", "native_head"):
                        feat = query["features"][layer].to(device)
                        donor_feat = donor["features"][layer].to(device)
                        donor_z = donor_feat.unsqueeze(0)
                        donor_valid = torch.ones(donor_z.shape[:2], dtype=torch.bool,
                                                 device=device)
                        conditions[f"{layer}_other_image_full"] = float(ce_at(
                            qobj, donor_z, donor_valid, positions))
                        conditions[f"{layer}_other_image_mean"] = float(ce_at(
                            qobj, donor_feat.mean(0, keepdim=True).unsqueeze(0),
                            None, positions))
                        for region_name, indices in region_sets.items():
                            selected = feat[indices].unsqueeze(0)
                            valid = torch.ones(selected.shape[:2], dtype=torch.bool,
                                               device=device)
                            conditions[f"{layer}_{region_name}"] = float(ce_at(
                                qobj, selected, valid, positions))
                            conditions[f"{layer}_{region_name}_mean"] = float(ce_at(
                                qobj, selected.mean(1, keepdim=True), None, positions))
                        conditions[f"{layer}_full_mean"] = float(ce_at(
                            qobj, feat.mean(0, keepdim=True).unsqueeze(0), None, positions))
                    for layer in ("z", "native"):
                        for region_name, indices in region_sets.items():
                            x = pooled(query["features"][layer], indices).unsqueeze(0)
                            pred = ridges[layer].predict(x)[0].float().to(device)
                            conditions[f"ridge_{layer}_{region_name}_mean"] = float(ce_at(
                                qobj, pred.reshape(1, 1, -1), None, positions))
                        prior = ridges[layer].y_mean.float().to(device)
                        conditions[f"ridge_{layer}_train_prior"] = float(ce_at(
                            qobj, prior.reshape(1, 1, -1), None, positions))
                    zero_z = torch.zeros(1, 1, cfg.dim, device=device)
                    zero_valid = torch.zeros(1, 1, dtype=torch.bool, device=device)
                    conditions["zero_source_invalid"] = float(ce_at(
                        qobj, zero_z, zero_valid, positions))
                    conditions["zero_source_valid"] = float(ce_at(
                        qobj, zero_z, None, positions))
                    answer = phrase["answer_z"].unsqueeze(0).to(device)
                    conditions["answer_phrase_z"] = float(ce_at(
                        qobj, answer, None, positions))
                    clean_text_z = query["text_z"].unsqueeze(0).to(device)
                    clean_text_valid = query["text_valid"].unsqueeze(0).to(device)
                    conditions["clean_text_full"] = float(ce_at(
                        qobj, clean_text_z, clean_text_valid, positions))
                    cond_out = {}
                    for name, own_ce in conditions.items():
                        rank0 = rank_from_other_ce(own_ce, other_ce)
                        cond_out[name] = {
                            "own_ce": own_ce,
                            "other_minus_own": statistics.fmean(other_ce) - own_ce,
                            "rank_zero_best": rank0, "top1": rank0 == 0,
                            "own_delta_vs_full": own_ce - own_full,
                            "margin_delta_vs_full": own_full - own_ce,
                        }
                    all_records.append({
                        "image_id": query["image_id"], "query_index": query_index,
                        "phrase": phrase["phrase"], "chain_id": phrase["chain_id"],
                        "occurrence_index": phrase["occurrence_index"],
                        "token_positions": phrase["token_positions"],
                        "donor_image_id": donor["image_id"],
                        "gt_patch_count": len(gt), "other_ce": other_ce,
                        "conditions": cond_out,
                    })
                print("READER", skip, query_index, query["image_id"], flush=True)
            names = sorted({n for r in all_records for n in r["conditions"]})
            summary = {}
            for name in names:
                rows = [r for r in all_records if name in r["conditions"]]
                c = lambda r: r["conditions"][name]  # noqa: E731
                summary[name] = {
                    "n": len(rows),
                    "own_ce_mean": statistics.fmean(c(r)["own_ce"] for r in rows),
                    "margin_mean": statistics.fmean(c(r)["other_minus_own"] for r in rows),
                    "own_delta_mean_vs_full": statistics.fmean(
                        c(r)["own_delta_vs_full"] for r in rows),
                    "margin_delta_mean_vs_full": statistics.fmean(
                        c(r)["margin_delta_vs_full"] for r in rows),
                    "margin_delta_ci95_vs_full": bootstrap_image_ci(
                        rows, lambda r: c(r)["margin_delta_vs_full"]),
                    "top1": sum(c(r)["top1"] for r in rows) / len(rows),
                    "mean_rank_1based": 1 + statistics.fmean(
                        c(r)["rank_zero_best"] for r in rows),
                }
            reader["windows"][str(skip)] = {
                "source_image_ids": [s["image_id"] for s in data],
                "summary": summary, "records": all_records}

    output = {
        "schema": "c166_region_layer_info_v1",
        "ckpt": str(Path(a.ckpt).resolve()), "step": step,
        "seed": a.seed, "lambda": a.lam, "image_size": image_size,
        "patch_size": patch_size, "counts": dict(counts),
        "ridge_target": "mean clean text online Z over current phrase token span",
        "ridge_x": "mean visual layer feature over GT positive-chain patch union",
        "ridge_eval": (f"train-only centering/fit; fixed lambda={a.lam:g}; "
                       "same-image candidate boxes ranked by cosine to predicted "
                       "student Z; 1-based best-positive rank"),
        "reader_protocol": ("phrase-only-mask query; clean-token CE labels; "
                            "decoder fp32; every candidate/intervention scored at "
                            "B=1 so SDPA/kernel shape does not confound tiny CE "
                            "differences; other full-source candidates fixed; "
                            "own-only counterfactual ranks; source list per window"),
        "requested_candidate_batch": a.candidate_batch,
        "layers": ridge_results, "layer_transitions": transitions,
        "reader": reader,
        "boundary": (
            "Ridge is linear learnability, not an information-theoretic bound; "
            "same-image annotated boxes are not proven negatives and area/center "
            "confounds remain. Reader ranks intervene only on own source; other "
            "candidates stay full. native_head = frozen native ViT -> current image "
            "projection -> current head, bypassing pos_embed/frontend/core; it is "
            "not a distribution-matched drop-in Z. head is pre-shared-core but "
            "post-frontend. answer_phrase_z contains only the current clean phrase "
            "span; clean_text_full contains the whole clean caption and is the "
            "C157 text-oracle counterpart. Mean/prior/random/wrong controls are "
            "essential because token count and source-distribution shifts can "
            "change CE without phrase-specific information. One train seed, two "
            "adjacent official val windows, no end-to-end training benefit."),
    }
    Path(a.output).write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    if a.features_output:
        torch.save({"train": train, "eval": eval_windows, "args": vars(a)},
                   a.features_output)
    print("WROTE", a.output, flush=True)


if __name__ == "__main__":
    main()
