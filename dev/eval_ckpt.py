"""通用：对指定 checkpoint 跑 ImageNet-1K holdout 评测（检索 + 解码样例）。
用法: python dev/eval_ckpt.py --ckpt <path> --manifest <path> [--num 64] [--seed 0]
只读，不改代码。用于归档诊断。依赖远程仓库 train_on_AutoDL.run_eval。
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

def main(argv=None):
    ap = argparse.ArgumentParser(description="对指定 checkpoint 跑 ImageNet-1K holdout 评测")
    ap.add_argument("--ckpt", required=True, help="checkpoint 路径")
    ap.add_argument("--manifest", required=True, help="数据 manifest 路径（必填）")
    ap.add_argument("--num", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    ckpt = Path(a.ckpt)
    manifest = Path(a.manifest)
    if not ckpt.is_file():
        print(f"error: checkpoint 文件不存在: {ckpt}", file=sys.stderr)
        return 1
    if not manifest.is_file():
        print(f"error: manifest 文件不存在: {manifest}", file=sys.stderr)
        return 1

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.train_on_AutoDL import run_eval
    args = SimpleNamespace(eval_samples=a.num, seed=a.seed)
    run_eval(args, str(manifest), str(ckpt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
