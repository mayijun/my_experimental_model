"""通用：对指定 checkpoint 跑 ImageNet-1K holdout 评测（检索 + 解码样例）。
用法: python dev/eval_ckpt.py --ckpt <path> --manifest <path> [--num 64] [--seed 0]
只读，不改代码。用于归档诊断。依赖远程仓库 train_on_AutoDL.run_eval。
"""
import argparse, sys, json
from pathlib import Path
from types import SimpleNamespace

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", default="/root/autodl-tmp/jepa_autodl/data/autodl_manifest.json")
    ap.add_argument("--num", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.train_on_AutoDL import run_eval
    args = SimpleNamespace(eval_samples=a.num, seed=a.seed)
    run_eval(args, a.manifest, a.ckpt)

if __name__ == "__main__":
    main()
