'只读：从 tfevents 提取 step_time 统计（吞吐 / 卡顿）+ 关键反塌缩曲线的阶段轨迹。\n\n通用诊断工具：把 events 文件路径作为唯一参数传入，不绑定任何 run / ckpt。\n远程运行：scp 到 /tmp 后\n  /root/JEPA/.venv/bin/python /tmp/diag_steprate.py <events> [--stride N]\n';import argparse,statistics;from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
def main():
	G=argparse.ArgumentParser();G.add_argument('events',help='tfevents 文件路径');G.add_argument('--stride',type=int,default=100,help='轨迹采样步长');args=G.parse_args();ea=EventAccumulator(args.events,size_guidance={'scalars':0});ea.Reload();D=set(ea.Tags().get('scalars',[]));print(f"events: {args.events}");print(f"scalar tags: {len(D)}");M='train/step_time_ms'
	if M in D:
		N=ea.Scalars(M);A=[A.value for A in N];n=len(A);S=sorted(A);E=statistics.mean(A);B=statistics.median(A);T,U=min(A),max(A);V=S[min(n-1,int(n*.95))]if n else .0;H=[A for A in N if A.value>2*B];print(f"\n=== step_time_ms (n={n}, 纯计算步：4 microbatch fwd/bwd + optim + EMA) ===");print(f"  mean={E:8.1f}  median={B:8.1f}  min={T:8.1f}  max={U:8.1f}  p95={V:8.1f}");print(f"  -> s/step  mean={E/1000:5.2f}   median={B/1000:5.2f}");print(f"  -> steps/h (mean)={3600/(E/1000):.0f}   (median)={3600/(B/1000):.0f}")
		if H:
			print(f"  stalls (>2x median={2*B:.0f}ms): {len(H)} 次")
			for I in H[:25]:print(f"      step {I.step:5d}  {I.value:8.0f}ms  ({I.value/1000:.2f}s)")
		else:print('  stalls (>2x median): none')
		O='train/images_per_sec'
		if O in D:J=[A.value for A in ea.Scalars(O)];print(f"  images_per_sec: mean={statistics.mean(J):.2f}  last={J[-1]:.2f}  (=batch {J[-1]*(E/1000):.1f} equiv)")
	else:print('\n(no train/step_time_ms tag)')
	P=['train/loss','train/align_spectral','train/token_spectral','train/escape_loss','train/align_gauss','train/token_ipr_img','train/z_std_img','train/z_std_txt','train/pooled_std_img','train/pooled_std_txt','train/grad_norm','train/lr','train/ema_l2','train/stage','train/p_anchor'];K={t:{A.step:A.value for A in ea.Scalars(t)}for t in P if t in D};steps=sorted({s for d in K.values()for s in d})
	if not steps:print('\n(no trajectory tags)');return
	Q,F=steps[0],steps[-1];C=[];L=Q
	while L<=F:C.append(L);L+=args.stride
	if C[-1]!=F:C.append(F)
	print(f"\n=== trajectory (stride={args.stride}, {len(C)} pts; step {Q}..{F}) ===");R=[(t,t.replace('train/','')[:11])for t in P if t in K];print('step  '+' '.join(s.rjust(11)for(A,s)in R))
	for s in C:
		row=[f"{s:5d}"]
		for(t,W)in R:v=K[t].get(s);row.append(f"{v:11.4f}"if v is not None else' '*11)
		print(' '.join(row))
if __name__=='__main__':main()