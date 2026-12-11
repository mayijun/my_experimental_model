'Poll a remote JEPA training run until it reaches a target step (or dies/errors).\n\nUsage: python dev/monitor_remote.py <target_step> <logdir_name> [logfile]\n  - logdir_name: run directory under $TB_LOGS_DIR (default /root/tf-logs)\n  - logfile: remote stdout log, default /root/train_<logdir_name>.log\n  - host: --host or SSH_HOST，支持 host 或 user@host；用户也可用 --user/SSH_USER。\n  - key: --key 或 SSH_KEY；未提供时使用 ssh 默认身份，不传 -i。\n  - 当前 AutoDL 实例入口：先 source 本地 .env.autodl（已 Gitignore；模板 .env.autodl.example）。\nExits when: step >= target, process dead, or errors found in log.\nPrints heartbeats every poll so the background log shows progress.\n';import argparse,os,re,subprocess,sys,time;from pathlib import Path
try:sys.stdout.reconfigure(line_buffering=True)
except Exception:0
def main(argv=None)->int:
	A=argparse.ArgumentParser(description='轮询远程 JEPA 训练直至目标步数或异常退出');A.add_argument('target_step',type=int,help='目标步数');A.add_argument('logdir_name',help='$TB_LOGS_DIR 下的 run 目录名');A.add_argument('logfile',nargs='?',help='远程 stdout 日志路径');A.add_argument('--host',default=os.environ.get('SSH_HOST'),help='SSH 主机或 [user@]host；默认 $SSH_HOST');A.add_argument('--user',default=os.environ.get('SSH_USER'),help='SSH 用户（也可把 user@ 写入 --host）；默认 $SSH_USER');A.add_argument('--port',default=os.environ.get('SSH_PORT','22'),help='SSH 端口；默认 $SSH_PORT 或 22');A.add_argument('--key',default=os.environ.get('SSH_KEY'),help='SSH 私钥路径；默认 $SSH_KEY，未设置时不传 -i');A.add_argument('--remote-repo',default=os.environ.get('REMOTE_REPO','/root/JEPA'),help='远程仓库路径；默认 $REMOTE_REPO 或 /root/JEPA');A.add_argument('--tb-logs-dir',default=os.environ.get('TB_LOGS_DIR','/root/tf-logs'),help='远程 TensorBoard 日志根目录；默认 $TB_LOGS_DIR 或 /root/tf-logs');A.add_argument('--proc-pattern',default=os.environ.get('PROC_PATTERN','train_on_AutoDL.py'),help='远程训练进程匹配模式；默认 $PROC_PATTERN 或 train_on_AutoDL.py');args=A.parse_args(argv)
	if not args.host:A.error('必须提供 --host 或设置 SSH_HOST；可先 source .env.autodl（可使用 [user@]host）')
	D=['ssh']
	if args.key:
		G=Path(args.key).expanduser()
		if not G.is_file():A.error(f"SSH_KEY/--key 指定的私钥不存在: {G}")
		D.extend(['-i',str(G)])
	D.extend(['-p',str(args.port),'-o','ConnectTimeout=15','-o','StrictHostKeyChecking=accept-new']);E=args.host
	if args.user and'@'not in E:E=f"{args.user}@{E}"
	D.append(E);target=args.target_step;I=args.logdir_name;H=args.logfile or f"/root/train_{I}.log";J=args.remote_repo;O=args.tb_logs_dir;P=args.proc_pattern
	def C(cmd,timeout=90):
		try:A=subprocess.run(D+[cmd],capture_output=True,text=True,timeout=timeout);return(A.stdout or'')+(A.stderr or'')
		except Exception as B:return f"EXC: {B}"
	def K():out=C(f"grep '^step ' {H} 2>/dev/null | tail -1");m=re.search('step\\s+(\\d+)',out);return int(m.group(1))if m else None
	def L():
		cmd=f"cd {J} && export PYTHONPATH={J} && F=$(ls -t {O}/{I}/events.out.tfevents* 2>/dev/null | head -1); .venv/bin/python dev/diag_tfevents.py \"$F\" 2>&1 | grep -E 'max step|train/loss |train/align_spectral|train/z_std|train/readout_cos'";out=''
		for A in range(3):
			out=C(cmd)
			if'max step'in out:return out
			time.sleep(10)
		return out
	B=time.time();M=-1;F=0
	while True:
		Q='ALIVE'in C(f"pgrep -f '{P}' >/dev/null && echo ALIVE || echo DEAD")
		if not Q:
			step=K()
			if step is not None and step>=target:print(f"[{int(time.time()-B)}s] PROCESS EXITED cleanly after step {step} (target reached)");print('=== final tfevents metrics ===');print(L());return 0
			print(f"[{int(time.time()-B)}s] PROCESS DEAD (last step={step}) — exiting");print(C(f"tail -15 {H}"));return 2
		N=C(f"grep -iE 'error|traceback|out of memory|oom|nan|killed' {H} 2>/dev/null | tail -3")
		if N.strip():print(f"[{int(time.time()-B)}s] ERRORS in log:\n{N}");return 3
		step=K()
		if step is None:print(f"[{int(time.time()-B)}s] (no step line yet)")
		else:
			print(f"[{int(time.time()-B)}s] step={step} target={target}")
			if step>=target:print(f"REACHED_TARGET {step}");print('=== final tfevents metrics ===');print(L());return 0
			if step==M:
				F+=1
				if F>=30:print(f"[{int(time.time()-B)}s] STALLED at step {step} for {F} polls — exiting");return 4
			else:F=0
			M=step
		time.sleep(120)
if __name__=='__main__':sys.exit(main())