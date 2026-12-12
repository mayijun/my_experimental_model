"""Read-only semantic-alignment probe for the sample-level Z interface.

For a checkpoint, extract three sample-level representations in one clean forward
pass per eval pair:

  g       frozen SigLIP teacher pooler -> fixed JL projection -> LayerNorm
  content masked-mean of the student final Z tokens
  hybrid  [normalize(g); 0.5 * normalize(content)]

Then measure both instance retrieval and caption-level semantic overlap:

  instance i2t/t2i top1          exact paired-caption retrieval
  semantic share top1            top-1 *other* caption shares >=1 content word
  semantic jaccard top1          mean Jaccard of content-word sets
  random share / jaccard         same statistics over all non-self pairs

Semantic share above the random baseline is evidence that the representation
retrieves captions about the same content, not only the exact paired caption.
It is a weak, caption-word-level proxy: it does not prove compositional
understanding, entailment, or human-verified semantic labels.  Read-only: loads
a checkpoint, never writes weights, and does not build target/anchor/decoder.

Usage:
  JEPA_REPO=/root/JEPA python dev/probe_semantic_alignment.py CKPT MANIFEST \
    --output /root/autodl-tmp/semantic.json --samples 512 --seed 123
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator
from dev.common.eval_set import load_fixed_eval
from inference.run import load_checkpoint
from model.encoder import masked_token_mean
from model.representation import teacher_bank_key

_STOP = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at",
    "by", "for", "with", "from", "as", "is", "are", "was", "were", "be", "been",
    "being", "it", "its", "this", "that", "these", "those", "there", "here",
    "he", "she", "they", "them", "his", "her", "their", "its", "we", "you",
    "i", "me", "my", "our", "your", "not", "no", "do", "does", "did", "has",
    "have", "had", "can", "could", "will", "would", "may", "might", "must",
    "into", "onto", "over", "under", "near", "next", "while", "when", "where",
    "who", "whom", "which", "what", "how", "than", "then", "so", "up", "down",
    "out", "off", "about", "across", "through", "between", "some", "many",
    "two", "three", "one", "several", "very", "also", "just", "like", "get",
}


def _words(caption: str):
    tokens = re.findall(r"[a-z0-9]+", caption.lower())
    return {t for t in tokens if len(t) >= 3 and t not in _STOP}


def _jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _share(a, b):
    return 1.0 if (a & b) else 0.0


def _retrieval(q, k):
    qn = F.normalize(q.float(), dim=1)
    kn = F.normalize(k.float(), dim=1)
    sim = qn @ kn.t()
    n = sim.size(0)
    labels = torch.arange(n)
    i2t = float((sim.argmax(dim=1) == labels).float().mean())
    t2i = float((sim.argmax(dim=0) == labels).float().mean())
    own = sim.diag()
    other = (sim.sum(dim=1) - own) / max(n - 1, 1)
    return sim, {
        "n": int(n),
        "i2t_top1": i2t,
        "t2i_top1": t2i,
        "own_minus_other": float((own - other).mean()),
    }


def _semantic(sim, words):
    """Caption-word semantic overlap of top-1 retrieval, plus random baseline."""
    n = sim.size(0)
    i2t_idx = sim.argmax(dim=1).tolist()
    t2i_idx = sim.argmax(dim=0).tolist()
    i2t_share = i2t_jac = 0.0
    t2i_share = t2i_jac = 0.0
    for i, j in enumerate(i2t_idx):
        if j == i:
            continue
        i2t_share += _share(words[i], words[j])
        i2t_jac += _jaccard(words[i], words[j])
    for j, i in enumerate(t2i_idx):
        if i == j:
            continue
        t2i_share += _share(words[i], words[j])
        t2i_jac += _jaccard(words[i], words[j])
    denom = max(n - 1, 1)
    rand_share = rand_jac = 0.0
    count = 0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            rand_share += _share(words[i], words[j])
            rand_jac += _jaccard(words[i], words[j])
            count += 1
    denom_all = max(count, 1)
    return {
        "i2t_semantic_share_top1": i2t_share / denom,
        "i2t_semantic_jaccard_top1": i2t_jac / denom,
        "t2i_semantic_share_top1": t2i_share / denom,
        "t2i_semantic_jaccard_top1": t2i_jac / denom,
        "random_semantic_share": rand_share / denom_all,
        "random_semantic_jaccard": rand_jac / denom_all,
        "vocab_size": int(len({w for s in words for w in s})),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest")
    p.add_argument("--split", default="eval")
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--eval-pt", default=None,
                   help="固定导出 eval 集（dev/export_eval_set.py）；提供时忽略 manifest 流")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("该探针需要 CUDA（checkpoint 按 bf16 加载）")
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    model.eval()
    pad_id = tokenizer.pad_id
    dim = int(cfg.dim)

    if args.eval_pt:
        images, text_ids, captions, _meta = load_fixed_eval(args.eval_pt)
        n_total = int(images.size(0))
        stream = None
    else:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        if args.split not in manifest or not manifest[args.split]:
            raise SystemExit(f"manifest 缺少非空 split={args.split!r}")
        stream = mixture_iterator(
            manifest[args.split], tokenizer, pad_id, cfg.text_len, cfg.image_size,
            seed=args.seed, shuffle_buffer=0, include_source=False, augment=False)
        n_total = int(args.samples)
        images = text_ids = captions = None

    captured = {}

    def _hook(name):
        def fn(module, inputs, output):
            captured[name] = output.pooler_output.detach()
        return fn

    handles = [
        model.image_online.patch_embed.vision.register_forward_hook(_hook("image")),
        model.text_online.patch_embed.text.register_forward_hook(_hook("text")),
    ]
    special = set(getattr(tokenizer.tok, "all_special_ids", []) or [])
    special.update({int(pad_id), int(getattr(cfg, "text_mask_id", 4))})

    g_i, g_t, c_i, c_t, words = [], [], [], [], []
    with torch.no_grad():
        for idx in range(min(int(args.samples), n_total)):
            if stream is not None:
                d, ids = next(stream)
                cap = None
            else:
                d = images[idx].float() / 255.0
                ids = text_ids[idx].long()
                cap = captions[idx] if idx < len(captions) else None
            d = d.unsqueeze(0).to(device=device, dtype=torch.float32)
            ids = torch.as_tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
            valid_t = ids != pad_id
            if int(valid_t.sum()) == 0:
                continue
            captured.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z_i, valid_i = model.image_online(d)
                z_t, _ = model.text_online(ids, pad_id=pad_id)
            if "image" not in captured or "text" not in captured:
                raise RuntimeError("未捕获 SigLIP teacher pooler；请检查前端类型")
            c_i.append(masked_token_mean(z_i.float(), valid_i)[0].cpu())
            c_t.append(masked_token_mean(z_t.float(), valid_t)[0].cpu())
            g_i.append(captured["image"].float()[0].cpu())
            g_t.append(captured["text"].float()[0].cpu())
            if cap is None:
                toks = [int(t) for t in ids[0].tolist() if int(t) not in special]
                cap = tokenizer.tok.decode(toks, skip_special_tokens=True)
            words.append(_words(cap))
    for h in handles:
        h.remove()
    if len(g_i) < 60:
        raise SystemExit(f"有效样本只有 {len(g_i)}，至少需要 60")

    R = getattr(model, "teacher_global_proj", None)
    if R is None:
        fbh = getattr(model, "frozen_bank_head", None)
        if fbh is not None and bool(getattr(fbh, "shared", False)):
            R = fbh.shared_proj.net.weight.detach().float()
            print("[info] teacher_global_proj 缺失；使用 ckpt 内 frozen_bank_head 权重")
    if R is None:
        th = int(g_i[0].numel())
        gen = torch.Generator(device="cpu").manual_seed(
            int(getattr(cfg, "teacher_global_token_seed", 20261211)))
        q, _ = torch.linalg.qr(torch.randn(th, dim, generator=gen, dtype=torch.float64))
        R = (q.float().t() * (th / dim) ** 0.5).to(device)
    else:
        R = R.float()
    GI = F.layer_norm(torch.stack(g_i).to(device) @ R.t(), (dim,)).cpu()
    GT = F.layer_norm(torch.stack(g_t).to(device) @ R.t(), (dim,)).cpu()
    GIl = F.normalize(torch.stack(g_i).to(device) @ R.t(), dim=-1).cpu()
    GTl = F.normalize(torch.stack(g_t).to(device) @ R.t(), dim=-1).cpu()
    # JL 参考：即使 ckpt 有 bank 头，也保留固定 JL + LN 的旧接口。
    th = int(g_i[0].numel())
    gen = torch.Generator(device="cpu").manual_seed(
        int(getattr(cfg, "teacher_global_token_seed", 20261211)))
    q_jl, _ = torch.linalg.qr(torch.randn(th, dim, generator=gen, dtype=torch.float64))
    R_jl = (q_jl.float().t() * (th / dim) ** 0.5).to(device)
    GI_jl = F.layer_norm(torch.stack(g_i).to(device) @ R_jl.t(), (dim,)).cpu()
    GT_jl = F.layer_norm(torch.stack(g_t).to(device) @ R_jl.t(), (dim,)).cpu()
    CI = torch.stack(c_i)
    CT = torch.stack(c_t)

    reps = {
        "g_jl_ln": (GI_jl, GT_jl),
        "g_only": (GI, GT),
        "g_l2": (GIl, GTl),
        "content": (CI, CT),
        "hybrid_jl_0.5": (
            torch.cat([F.normalize(GI_jl, dim=-1), 0.5 * F.normalize(CI, dim=-1)], dim=1),
            torch.cat([F.normalize(GT_jl, dim=-1), 0.5 * F.normalize(CT, dim=-1)], dim=1),
        ),
        "hybrid_0.5": (
            torch.cat([F.normalize(GI, dim=-1), 0.5 * F.normalize(CI, dim=-1)], dim=1),
            torch.cat([F.normalize(GT, dim=-1), 0.5 * F.normalize(CT, dim=-1)], dim=1),
        ),
        "hybrid_l2_0.5": (
            torch.cat([GIl, 0.5 * F.normalize(CI, dim=-1)], dim=1),
            torch.cat([GTl, 0.5 * F.normalize(CT, dim=-1)], dim=1),
        ),
    }
    fbh = getattr(model, "frozen_bank_head", None)
    if fbh is not None:
        with torch.no_grad():
            shared = bool(getattr(fbh, "shared", False))
            W_i = (fbh.shared_proj.net.weight if shared
                   else fbh.image_proj.net.weight).detach().float()
            W_t = (fbh.shared_proj.net.weight if shared
                   else fbh.text_proj.net.weight).detach().float()
            q_i = getattr(model, "frozen_bank_queue_image", None)
            q_t = getattr(model, "frozen_bank_queue_text", None)
            rows_i = q_i.snapshot() if q_i is not None else None
            rows_t = q_t.snapshot() if q_t is not None else None
            BI = teacher_bank_key(torch.stack(g_i).to(device), W_i, rows_i).cpu()
            BT = teacher_bank_key(torch.stack(g_t).to(device), W_t, rows_t).cpu()
        reps["bank_centered"] = (BI, BT)
        reps["hybrid_bank_0.5"] = (
            torch.cat([BI, 0.5 * F.normalize(CI, dim=-1)], dim=1),
            torch.cat([BT, 0.5 * F.normalize(CT, dim=-1)], dim=1),
        )
    report = {
        "kind": "semantic_alignment_probe",
        "ckpt": str(args.ckpt),
        "manifest": str(args.manifest),
        "eval_pt": str(args.eval_pt) if args.eval_pt else None,
        "split": args.split,
        "seed": int(args.seed),
        "requested_samples": int(args.samples),
        "valid_samples": len(words),
        "boundary": (
            "caption-word overlap is a weak semantic proxy; random baseline is the "
            "same statistic over all non-self pairs. It does not prove compositionality, "
            "entailment, human-verified labels, or causal alignment; no weights modified."
        ),
        "representations": {},
    }
    n = len(words)
    gen = torch.Generator().manual_seed(int(args.seed))
    perm = torch.randperm(n, generator=gen)
    n_train = max(1, int(round(0.6 * n)))
    n_val = max(1, int(round(0.2 * n)))
    hold = perm[n_train + n_val:]
    report["holdout_size"] = int(hold.numel())
    for name, (qi, qt) in reps.items():
        sim, inst = _retrieval(qi, qt)
        sem = _semantic(sim, words)
        sub = sim[hold][:, hold]
        hold_words = [words[int(i)] for i in hold.tolist()]
        _, hinst = _retrieval(qi[hold], qt[hold])
        hsem = _semantic(sub, hold_words)
        report["representations"][name] = {
            **inst, **sem,
            "holdout": {**hinst, **hsem},
        }
    qi0, qt0 = reps["g_only"]
    report["debug"] = {
        "R_sum": float(R.sum()),
        "g_image0": [float(x) for x in g_i[0][:3]],
        "g_text0": [float(x) for x in g_t[0][:3]],
        "sim_sum": float((F.normalize(qi0, dim=-1) @ F.normalize(qt0, dim=-1).t()).sum()),
        "words0": sorted(words[0])[:8],
        "first_caption": (captions[0] if args.eval_pt and captions else ""),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["representations"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
