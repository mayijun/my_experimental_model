"""Poll a remote JEPA training run until it reaches a target step (or dies/errors).

Usage: python dev/monitor_remote.py <target_step> <logdir_name> [logfile]
  - logdir_name: e.g. abcd_run_1b_v2  (under /root/tf-logs/)
  - logfile: remote stdout log, default /root/train_<logdir_name>.log
Exits when: step >= target, process dead, or errors found in log.
Prints heartbeats every poll so the background log shows progress.
"""
import subprocess, sys, time, re

# 重定向到文件时默认块缓冲，心跳看不见；改行缓冲确保后台日志实时可见、完成时必 flush。
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

SSH = ["ssh", "-i", "/home/simon-ma/.ssh/jepa_autodl", "-p", "25529",
       "-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=accept-new",
       "root@connect.nma1.seetacloud.com"]

target = int(sys.argv[1])
logdir = sys.argv[2]
logfile = sys.argv[3] if len(sys.argv) > 3 else f"/root/train_{logdir}.log"

def remote(cmd, timeout=90):
    try:
        r = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return f"EXC: {e}"

def max_step():
    # 解析 stdout 日志最后一个 step 行（每 25 步 flush=True，无 tfevents 半写竞态、不依赖 tensorboard）。
    out = remote(f"grep '^step ' {logfile} 2>/dev/null | tail -1")
    m = re.search(r"step\s+(\d+)", out)
    return int(m.group(1)) if m else None


def diag_metrics():
    """到达目标后跑一次 tfevents 诊断，带重试（活文件偶发半写）。"""
    cmd = (f"cd /root/JEPA && export PYTHONPATH=/root/JEPA && "
           f"F=$(ls -t /root/tf-logs/{logdir}/events.out.tfevents* 2>/dev/null | head -1); "
           f".venv/bin/python dev/diag_tfevents.py \"$F\" 2>&1 | "
           f"grep -E 'max step|train/loss |train/lambda|train/health|train/z_std|train/rate '")
    for _ in range(3):
        out = remote(cmd)
        if "max step" in out:
            return out
        time.sleep(10)
    return out  # 最后一次结果，哪怕失败也返回供排查

t0 = time.time()
last_step = -1
stall = 0
while True:
    # liveness（先查步数：正常跑完会退出，须与真正崩溃区分）
    alive = "ALIVE" in remote("pgrep -f 'train_on_AutoDL.py' >/dev/null && echo ALIVE || echo DEAD")
    if not alive:
        s = max_step()
        if s is not None and s >= target:
            print(f"[{int(time.time()-t0)}s] PROCESS EXITED cleanly after step {s} (target reached)")
            print("=== final tfevents metrics ===")
            print(diag_metrics())
            sys.exit(0)
        print(f"[{int(time.time()-t0)}s] PROCESS DEAD (last step={s}) — exiting")
        print(remote(f"tail -15 {logfile}"))
        sys.exit(2)
    # errors
    err = remote(f"grep -iE 'error|traceback|out of memory|oom|nan|killed' {logfile} 2>/dev/null | tail -3")
    if err.strip():
        print(f"[{int(time.time()-t0)}s] ERRORS in log:\n{err}")
        sys.exit(3)
    s = max_step()
    if s is None:
        print(f"[{int(time.time()-t0)}s] (no step line yet)")
    else:
        print(f"[{int(time.time()-t0)}s] step={s} target={target}")
        if s >= target:
            print(f"REACHED_TARGET {s}")
            print("=== final tfevents metrics ===")
            print(diag_metrics())
            sys.exit(0)
        if s == last_step:
            stall += 1
            if stall >= 30:  # ~60 min no progress
                print(f"[{int(time.time()-t0)}s] STALLED at step {s} for {stall} polls — exiting")
                sys.exit(4)
        else:
            stall = 0
        last_step = s
    time.sleep(120)
