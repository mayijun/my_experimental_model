"""Poll a remote JEPA training run until it reaches a target step (or dies/errors).

Usage: python dev/monitor_remote.py <target_step> <logdir_name> [logfile]
  - logdir_name: run directory under $TB_LOGS_DIR (default /root/tf-logs)
  - logfile: remote stdout log, default /root/train_<logdir_name>.log
  - host: --host or SSH_HOST，支持 host 或 user@host；用户也可用 --user/SSH_USER。
  - key: --key 或 SSH_KEY；未提供时使用 ssh 默认身份，不传 -i。
  - 当前 AutoDL 实例入口：先 source 本地 .env.autodl（已 Gitignore；模板 .env.autodl.example）。
Exits when: step >= target, process dead, or errors found in log.
Prints heartbeats every poll so the background log shows progress.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# 重定向到文件时默认块缓冲，心跳看不见；改行缓冲确保后台日志实时可见、完成时必 flush。
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="轮询远程 JEPA 训练直至目标步数或异常退出")
    parser.add_argument("target_step", type=int, help="目标步数")
    parser.add_argument("logdir_name", help="$TB_LOGS_DIR 下的 run 目录名")
    parser.add_argument("logfile", nargs="?", help="远程 stdout 日志路径")
    parser.add_argument("--host", default=os.environ.get("SSH_HOST"),
                        help="SSH 主机或 [user@]host；默认 $SSH_HOST")
    parser.add_argument("--user", default=os.environ.get("SSH_USER"),
                        help="SSH 用户（也可把 user@ 写入 --host）；默认 $SSH_USER")
    parser.add_argument("--port", default=os.environ.get("SSH_PORT", "22"),
                        help="SSH 端口；默认 $SSH_PORT 或 22")
    parser.add_argument("--key", default=os.environ.get("SSH_KEY"),
                        help="SSH 私钥路径；默认 $SSH_KEY，未设置时不传 -i")
    parser.add_argument("--remote-repo", default=os.environ.get("REMOTE_REPO", "/root/JEPA"),
                        help="远程仓库路径；默认 $REMOTE_REPO 或 /root/JEPA")
    parser.add_argument("--tb-logs-dir", default=os.environ.get("TB_LOGS_DIR", "/root/tf-logs"),
                        help="远程 TensorBoard 日志根目录；默认 $TB_LOGS_DIR 或 /root/tf-logs")
    parser.add_argument("--proc-pattern", default=os.environ.get("PROC_PATTERN", "train_on_AutoDL.py"),
                        help="远程训练进程匹配模式；默认 $PROC_PATTERN 或 train_on_AutoDL.py")
    args = parser.parse_args(argv)

    if not args.host:
        parser.error("必须提供 --host 或设置 SSH_HOST；可先 source .env.autodl（可使用 [user@]host）")

    ssh = ["ssh"]
    if args.key:
        key_path = Path(args.key).expanduser()
        if not key_path.is_file():
            parser.error(f"SSH_KEY/--key 指定的私钥不存在: {key_path}")
        ssh.extend(["-i", str(key_path)])
    ssh.extend([
        "-p", str(args.port),
        "-o", "ConnectTimeout=15",
        "-o", "StrictHostKeyChecking=accept-new",
    ])
    destination = args.host
    if args.user and "@" not in destination:
        destination = f"{args.user}@{destination}"
    ssh.append(destination)

    target = args.target_step
    logdir = args.logdir_name
    logfile = args.logfile or f"/root/train_{logdir}.log"
    remote_repo = args.remote_repo
    tb_logs_dir = args.tb_logs_dir
    proc_pattern = args.proc_pattern

    def remote(cmd, timeout=90):
        try:
            r = subprocess.run(ssh + [cmd], capture_output=True, text=True, timeout=timeout)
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
        cmd = (f"cd {remote_repo} && export PYTHONPATH={remote_repo} && "
               f"F=$(ls -t {tb_logs_dir}/{logdir}/events.out.tfevents* 2>/dev/null | head -1); "
               f".venv/bin/python dev/diag_tfevents.py \"$F\" 2>&1 | "
               f"grep -E 'max step|train/loss |train/align_spectral|train/z_std|train/readout_cos'")
        out = ""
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
        alive = "ALIVE" in remote(f"pgrep -f '{proc_pattern}' >/dev/null && echo ALIVE || echo DEAD")
        if not alive:
            step = max_step()
            if step is not None and step >= target:
                print(f"[{int(time.time() - t0)}s] PROCESS EXITED cleanly after step {step} (target reached)")
                print("=== final tfevents metrics ===")
                print(diag_metrics())
                return 0
            print(f"[{int(time.time() - t0)}s] PROCESS DEAD (last step={step}) — exiting")
            print(remote(f"tail -15 {logfile}"))
            return 2
        # errors
        err = remote(f"grep -iE 'error|traceback|out of memory|oom|nan|killed' {logfile} "
                     f"2>/dev/null | tail -3")
        if err.strip():
            print(f"[{int(time.time() - t0)}s] ERRORS in log:\n{err}")
            return 3
        step = max_step()
        if step is None:
            print(f"[{int(time.time() - t0)}s] (no step line yet)")
        else:
            print(f"[{int(time.time() - t0)}s] step={step} target={target}")
            if step >= target:
                print(f"REACHED_TARGET {step}")
                print("=== final tfevents metrics ===")
                print(diag_metrics())
                return 0
            if step == last_step:
                stall += 1
                if stall >= 30:  # ~60 min no progress
                    print(f"[{int(time.time() - t0)}s] STALLED at step {step} for {stall} polls — exiting")
                    return 4
            else:
                stall = 0
            last_step = step
        time.sleep(120)


if __name__ == "__main__":
    sys.exit(main())
