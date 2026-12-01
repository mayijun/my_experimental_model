#!/usr/bin/env python3
"""打印 checkpoint cfg 的全部字段，供与 build_config(preset) 默认值 diff。
远程：scp 后 /root/JEPA/.venv/bin/python /tmp/diff_cfg_vs_default.py <ckpt> > /tmp/cfg_full.txt
"""
import sys, json, torch

path = sys.argv[1]
ck = torch.load(path, map_location="cpu", weights_only=False)
cfg = ck["cfg"]
d = cfg if isinstance(cfg, dict) else cfg.__dict__
print("STEP", ck.get("step"))
for k in sorted(d.keys()):
    v = d[k]
    if isinstance(v, (int, float, str, bool)) or v is None:
        print(f"{k} = {v!r}")
    else:
        print(f"{k} = <{type(v).__name__}>")
