'Read a TensorBoard events file and dump scalar progress + key anti-collapse metrics.\n\nUsage:\n  .venv/bin/python dev/diag_tfevents.py <events_file>\n';import argparse,sys;from pathlib import Path;from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
def print_trajectory(ea):
	D=set(ea.Tags().get('scalars',[]));B=['train/loss','train/z_std_img','train/z_std_txt','train/token_ipr_img','train/align','train/align_spectral','train/escape_loss','train/grad_norm'];A={t:[(A.step,A.value)for A in ea.Scalars(t)]for t in B if t in D};A={t:A for(t,A)in A.items()if A};steps=sorted({step for A in A.values()for(step,B)in A})
	if not A or not steps:print('(no requested scalar data or logged steps found)');return 0
	print(f"step range: {steps[0]}..{steps[-1]} ({len(steps)} logged)");print('step  '+'  '.join(t.replace('train/','')[:12].rjust(12)for t in B if t in A))
	for step in steps:
		row=[f"{step:5d}"]
		for C in B:
			if C in A:value=dict(A[C]).get(step);row.append(f"{value:12.4f}"if value is not None else' '*12)
		print('  '.join(row))
	return 0
def main(argv=None):
	F=argparse.ArgumentParser(description='Dump TensorBoard 标量进度和关键反塌缩指标');F.add_argument('events_file',help='TensorBoard events 文件或日志目录');F.add_argument('--trajectory',action='store_true',help='输出关键指标的逐步对齐表（原 diag_traj 功能）');args=F.parse_args(argv);path=Path(args.events_file)
	if not path.exists():print(f"error: events 文件或目录不存在: {path}",file=sys.stderr);return 1
	ea=EventAccumulator(str(path),size_guidance={'scalars':0});ea.Reload()
	if args.trajectory:return print_trajectory(ea)
	B=ea.Tags().get('scalars',[]);print(f"scalar tags: {len(B)}")
	if not B:print('(no scalars yet)');return 0
	G=0;D={}
	for t in B:
		A=ea.Scalars(t)
		if A:G=max(G,A[-1].step);D[t]=A[-1].step,A[-1].value,len(A)
	print(f"max step seen: {G}");print(f"tags with data: {len(D)}");J=['train/loss','train/jepa','train/recon_img','train/recon_txt','train/align','train/align_spectral','train/token_spectral','train/escape_loss','train/align_higher','train/align_gauss','train/z_std_img','train/z_std_txt','train/pooled_std_img','train/pooled_std_txt','train/token_ipr_img','train/token_ipr_txt','train/readout_cos_img','train/align_std','train/grad_norm','train/lr'];print('\n=== key metrics (last value @ step) ===')
	for t in J:
		if t in D:s,v,n=D[t];print(f"  {t:28s} step={s:5d}  value={v:+.4f}  (n={n})")
		else:
			H=t.replace('train/','');C=None
			for E in B:
				if E.endswith('/'+H)or E==H:
					A=ea.Scalars(E)
					if A:C=E,A[-1].step,A[-1].value;break
			if C:print(f"  {t:28s} [tag={C[0]}] step={C[1]:5d} value={C[2]:+.4f}")
			else:print(f"  {t:28s} (absent)")
	print('\n=== loss trajectory (every ~250 steps) ===')
	for t in['train/loss','loss']:
		if t in B:
			A=ea.Scalars(t);K=max(1,len(A)//12)
			for I in A[::K][:15]:print(f"  step {I.step:5d}  loss={I.value:+.4f}")
			break
	return 0
if __name__=='__main__':sys.exit(main())