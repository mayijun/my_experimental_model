#!/usr/bin/env python3
"""C189-style read-only text-layer answer restoration oracle.

For each phrase, encode clean and phrase-masked text.  At a chosen encoder
site, restore only the current phrase positions from the clean activation while
letting the remaining encoder blocks run.  Controls move the same number of
clean vectors to non-target positions or restore a different phrase's vectors.
The decoder and clean CE labels never change.

This is an information-path diagnostic, not a retrieval protocol or a training
objective.  Early proj/frontend activations may be wider than d, but the
existing downstream head/core still runs before the unchanged decoder.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.probe_region_phrase import (  # noqa: E402
    phrase_token_indices, read_annotations, read_sentences_official,
)
from training.losses import maybe_autocast  # noqa: E402


def restore_at_positions(hidden, clean_hidden, positions):
    """Return a clone with clean rows at positions; no in-place autograd mutation."""
    out = hidden.clone()
    index = torch.as_tensor(positions, dtype=torch.long, device=hidden.device)
    out[:, index, :] = clean_hidden[:, index, :].to(out.dtype)
    return out


def mask_phrase_ids(ids, positions, mask_id, pad_id=None):
    """Clone IDs and mask exactly the requested non-pad phrase positions."""
    index = torch.as_tensor(positions, dtype=torch.long, device=ids.device)
    if index.ndim != 1 or index.numel() == 0:
        raise ValueError("positions must be a nonempty 1-D sequence")
    if len(set(int(x) for x in positions)) != index.numel():
        raise ValueError("duplicate phrase positions")
    if pad_id is not None and bool((ids[:, index] == pad_id).any()):
        raise ValueError("phrase positions include pad tokens")
    out = ids.clone()
    out[:, index] = mask_id
    return out


def make_control_positions(positions, valid_length, generator):
    """Choose the same number of non-target positions from the valid prefix."""
    forbidden = set(int(x) for x in positions)
    candidates = [i for i in range(int(valid_length)) if i not in forbidden]
    if len(candidates) < len(positions):
        return None
    order = torch.randperm(len(candidates), generator=generator).tolist()
    return [candidates[i] for i in order[:len(positions)]]


class SiteCapture:
    """Capture or replace a module output once during a forward."""

    def __init__(self, module, positions=None, clean=None, mode="capture"):
        self.module = module
        self.positions = positions
        self.clean = clean
        self.mode = mode
        self.value = None
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, _module, _inputs, output):
        if hasattr(output, "last_hidden_state"):
            tensor = output.last_hidden_state
        else:
            tensor = output[0] if isinstance(output, tuple) else output
        self.value = tensor.detach()
        if self.mode == "capture":
            return None
        replaced = restore_at_positions(tensor, self.clean, self.positions)
        if hasattr(output, "last_hidden_state"):
            output.last_hidden_state = replaced
            return output
        if isinstance(output, tuple):
            return (replaced,) + tuple(output[1:])
        return replaced

    def remove(self):
        self.handle.remove()


def site_module(encoder, site):
    if site == "text_tower":
        return encoder.patch_embed.text
    if site == "proj":
        return encoder.patch_embed.proj
    if site == "frontend":
        return encoder.frontend
    if site == "head":
        return encoder.head
    if site == "z":
        return encoder.core
    raise ValueError(f"unknown site {site}; expected text_tower|proj|frontend|head|z")


def decode_phrase_ce(model, z, ids, valid, positions):
    with torch.no_grad():
        hidden = model.text_decoder(z.float(), return_logits=False, valid=valid)
        logits = model.text_decoder.head(hidden[:, positions, :]).float()
        labels = ids[:, positions]
        ce = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="mean")
        return float(ce)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("entities_root")
    ap.add_argument("--eval-images", type=int, default=32)
    ap.add_argument("--eval-skips", default="0,32")
    ap.add_argument("--sites", default="text_tower,proj,frontend,head,z")
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=189)
    ap.add_argument("--max-phrases", type=int, default=2,
                    help="maximum eligible phrases per image; 0 = all (default 2)")
    ap.add_argument("--limit-phrases", type=int, default=0,
                    help="deprecated preflight alias; >0 overrides max-phrases")
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.text_decoder.float()
    pad_id, mask_id = tok.pad_id, tok.mask_id
    root = Path(args.entities_root)
    sites = [x.strip() for x in args.sites.split(",") if x.strip()]
    unknown = set(sites) - {"text_tower", "proj", "frontend", "head", "z"}
    if unknown:
        raise SystemExit(f"unknown sites: {sorted(unknown)}")

    def image_ids(split, limit, skip):
        lines = [x.strip() for x in (root / f"{split}.txt").read_text().splitlines() if x.strip()]
        return lines[skip:skip + limit * 3]

    def collect(image_id):
        anno = read_annotations(root / "Annotations" / f"{image_id}.xml")
        sentences = read_sentences_official(root / "Sentences" / f"{image_id}.txt")
        if not sentences or not anno["boxes"]:
            return None
        sentence = sentences[0]
        enc = tok.tok(sentence["sentence"], add_special_tokens=True,
                      return_offsets_mapping=True)
        raw = enc["input_ids"][:cfg.text_len]
        ids = torch.full((1, cfg.text_len), pad_id, dtype=torch.long)
        ids[0, :len(raw)] = torch.tensor(raw)
        phrases = []
        for occurrence, phrase in enumerate(sentence["phrases"]):
            if str(phrase["phrase_id"]) not in anno["boxes"]:
                continue
            pos = phrase_token_indices(
                sentence["sentence"], phrase["first_word_index"], phrase["phrase"],
                enc["offset_mapping"], cfg.text_len)
            if pos:
                phrases.append({"positions": pos, "occurrence": occurrence,
                                "phrase": phrase["phrase"],
                                "token_text": tok.tok.convert_ids_to_tokens(raw)
                                if hasattr(tok.tok, "convert_ids_to_tokens") else None})
            phrase_cap = args.limit_phrases or args.max_phrases
            if phrase_cap and len(phrases) >= phrase_cap:
                break
        if not phrases:
            return None
        return {"image_id": image_id, "ids": ids, "length": len(raw), "phrases": phrases}

    def encode_with_site(ids, site, positions=None, clean=None):
        module = site_module(model.text_online, site)
        capture = SiteCapture(module, positions, clean,
                              mode="restore" if clean is not None else "capture")
        try:
            with torch.no_grad(), maybe_autocast(device):
                z, valid = model.text_online(ids.to(device), pad_id=pad_id)
        finally:
            capture.remove()
        return z, valid, capture.value

    output = {
        "schema": "c189_text_layer_oracle_v1",
        "ckpt": str(Path(args.ckpt).resolve()), "step": blob.get("step"),
        "protocol": {
            "query": "phrase-only mask; clean labels at the same phrase positions",
            "restore": "replace only current phrase rows at the named module output, then run downstream encoder",
            "controls": "move same number of clean vectors to non-target positions where possible; full clean/masked/direct-Z",
            "decoder": "fp32, valid mask and content positions; no training/M-bar/EMA",
            "sites": sites,
            "boundary": "Answer leakage oracle, not a retrieval candidate or deployable encoder. Each early-site replacement continues through the original downstream head/core; no learned cross-width projection."},
        "windows": {},
    }

    for skip in [int(x) for x in args.eval_skips.split(",") if x.strip()]:
        data = []
        for image_id in image_ids("val", args.eval_images, skip):
            item = collect(image_id)
            if item is not None:
                data.append(item)
            if len(data) == args.eval_images:
                break
        if len(data) != args.eval_images:
            raise RuntimeError(f"got {len(data)} usable images at skip {skip}")
        records = []
        for item in data:
            ids = item["ids"].to(device)
            clean_valid = ids != pad_id
            with torch.no_grad(), maybe_autocast(device):
                clean_z, _ = model.text_online(ids, pad_id=pad_id)
            for phrase in item["phrases"]:
                pos = phrase["positions"]
                masked_ids = mask_phrase_ids(ids, pos, mask_id, pad_id)
                row = {"image_id": item["image_id"], "positions": pos,
                       "phrase": phrase["phrase"], "occurrence": phrase["occurrence"],
                       "conditions": {}}
                row["conditions"]["full_clean_z"] = decode_phrase_ce(
                    model, clean_z, ids, clean_valid, pos)
                with torch.no_grad(), maybe_autocast(device):
                    masked_z, masked_valid = model.text_online(masked_ids, pad_id=pad_id)
                row["conditions"]["masked_z"] = decode_phrase_ce(
                    model, masked_z, ids, masked_valid, pos)
                generator = torch.Generator().manual_seed(args.seed + skip + len(records))
                control_pos = make_control_positions(pos, item["length"], generator)
                for site in sites:
                    clean_site = None
                    if site != "z":
                        _, _, clean_site = encode_with_site(ids, site)
                        if clean_site is None:
                            raise RuntimeError(f"capture failed for {site}")
                    else:
                        clean_site = clean_z
                    restored_z, valid, _ = encode_with_site(
                        masked_ids, site, pos, clean_site)
                    row["conditions"][f"{site}_restore"] = decode_phrase_ce(
                        model, restored_z, ids, valid, pos)
                    if control_pos is not None:
                        # Move the clean phrase vectors to non-target rows while
                        # leaving the actual target rows masked.
                        masked_site = (encode_with_site(masked_ids, site)[2]
                                       if site != "z" else masked_z)
                        control_source = masked_site.clone()
                        control_source[:, control_pos, :] = clean_site[:, pos, :].to(
                            control_source.dtype)
                        control_z, valid, _ = encode_with_site(
                            masked_ids, site, control_pos, control_source)
                        row["conditions"][f"{site}_nontarget_move"] = decode_phrase_ce(
                            model, control_z, ids, valid, pos)
                records.append(row)
        output["windows"][str(skip)] = {"images": len(data), "records": records}
        Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
        print(f"skip={skip} records={len(records)} wrote={args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
