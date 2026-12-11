"""兼容入口：逐步关键指标表，实现见 dev/diag_tfevents.py --trajectory。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.diag_tfevents import main

if __name__ == "__main__":
    sys.exit(main(["--trajectory", *sys.argv[1:]]))
