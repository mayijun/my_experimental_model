'只读：dump checkpoint 中增量记忆 M̄ 的矩状态并审计 W/G/B 与 EMA。\n\n通用诊断工具：ckpt 路径是唯一必需参数，不绑定任何 run。对每个\n(modality, space) × (window/ema_fast/ema_slow/calib) 输出 n、均值范数、\n逐维 std 均值、gauss、PR/d、top1、rank99、数值秩上界和 PSD 负谱计数。\ntoken 槽另输出 G、N-G、trW/trC、trB/trC、C-W-B 残差及 W/B 谱。\n\n有限样本秩界只用于精确 window/calib：rank(W)<=min(d,N-G)，\nrank(B)<=min(d,G-1)。EMA 的 N/G 是分数加权计数，W/B 是历史混合摘要，\n只报告矩阵高度上界 d，不声称它们对应真实有限序列集合。\n\n用法：\n  PYTHONPATH=. .venv/bin/python dev/diag_mbar.py <ckpt> --json out.json\n远程只需 torch；在 repo 根目录运行以便导入 dev.common.stats。\n';import argparse,json,sys;from pathlib import Path;import torch;sys.path.insert(0,str(Path(__file__).resolve().parents[1]));from dev.common.stats import covariance_spectrum;SCALES='window','ema_fast','ema_slow','calib'
def _finite(value):
	if value is None:return None
	value=float(value);return value if value==value and abs(value)!=float('inf')else None
def audit_matrix(C,n):
	A=covariance_spectrum(C,n)
	if A['valid']:A['pr_over_d']=_finite(A['pr_over_d']);A['top1_energy']=_finite(A['top1_energy']);A['min_eigenvalue']=_finite(A['min_eigenvalue'])
	return A
def audit_entry(mod,space,ent):
	d=int(ent['window_C'].size(0));B={'modality':mod,'space':space,'d':d,'scales':{}}
	for scale in SCALES:
		E=ent.get(f"{scale}_n");C=ent.get(f"{scale}_C")
		if E is None or C is None:continue
		n=float(E)
		if n==.0:B['scales'][scale]={'n':.0,'empty':True};continue
		C=C.float();K=ent[f"{scale}_mu"].float();S=audit_matrix(C,n);L=C.diagonal()/max(n,1.);F=L.clamp_min(.0).sqrt();T=((L-1.)**2).mean();U=bool(torch.isfinite(C).all()and torch.isfinite(K).all()and torch.isfinite(E));G={'n':n,'empty':False,'fractional_count':scale.startswith('ema'),'mu_l2':float(K.norm()),'std_mean':float(F.mean()),'std_min':float(F.min()),'std_max':float(F.max()),'gauss':float(T),'finite':U,'spectrum':S}
		if space=='token':
			V=bool(ent.get(f"{scale}_within_valid",torch.tensor(False)).item());A=ent.get(f"{scale}_W");M=ent.get(f"{scale}_G")
			if V and A is not None and M is not None:A=A.float();D=float(M);H=C-A;I=float(C.diagonal().sum());N=float(A.diagonal().sum());O=float(H.diagonal().sum());W=C-A-H;J=scale in('window','calib');P=n-D;X=min(d,max(int(P),0))if J else d;Y=min(d,max(int(D)-1,0))if J else d;G['sequence']={'within_valid':True,'exact_finite_sample_decomposition':J,'g':D,'nu':P,'within_rank_cap':X,'between_rank_cap':Y,'trW_over_trC':N/max(I,1e-12),'trB_over_trC':O/max(I,1e-12),'trace_residual':I-N-O,'max_abs_C_minus_W_minus_B':float(W.abs().max()),'W_spectrum':audit_matrix(A,n),'B_spectrum':audit_matrix(H,max(D,1.))}
			else:G['sequence']={'within_valid':False}
		B['scales'][scale]=G
	Q=ent.get('window_n');R=ent.get('ema_slow_n')
	if Q is not None and R is not None and float(Q)>0 and float(R)>0:B['window_minus_ema_slow_mu_l2']=float((ent['window_mu']-ent['ema_slow_mu']).norm())
	if float(ent.get('ema_fast_n',torch.tensor(.0)))>0 and float(ent.get('ema_slow_n',torch.tensor(.0)))>0:B['ema_fast_minus_slow_mu_l2']=float((ent['ema_fast_mu']-ent['ema_slow_mu']).norm())
	return B
def _fmt(value,spec='.4f'):return format(float(value),spec)if value is not None else'nan'
def render(report):
	B=[f"== {report["ckpt"]}  step={report["step"]}  memory_bank entries: {report["entry_count"]}"]
	if not report['entries']:B.append('  (no memory_bank entries in ckpt)')
	for C in report['entries']:
		B.append(f"\n[{C["modality"]}::{C["space"]}] d={C["d"]}")
		for(scale,s)in C['scales'].items():
			if s.get('empty'):B.append(f"  {scale:10s} n=0 (empty)");continue
			D=s['spectrum'];B.append(f"  {scale:10s} n={s["n"]:10.3f}{"*"if s["fractional_count"]else" "} std={s["std_mean"]:.4f} gauss={s["gauss"]:.4f} PR/d={_fmt(D["pr_over_d"],".5f")} top1={_fmt(D["top1_energy"])} r99={D["rank99"]} cap={C["d"]} minλ={_fmt(D["min_eigenvalue"],".2e")} neg>{_fmt(D.get("psd_tolerance"),".1e")}:{D.get("psd_negative_count_above_tolerance")}"+('  <-- nonfinite'if not s['finite']else''));A=s.get('sequence')
			if A and A['within_valid']:E,F=A['W_spectrum'],A['B_spectrum'];B.append(f"  {"":10s} G={A["g"]:.3f} N-G={A["nu"]:.3f} trW/C={A["trW_over_trC"]:.4f} trB/C={A["trB_over_trC"]:.4f} max|C-W-B|={A["max_abs_C_minus_W_minus_B"]:.2e}"+('  (fractional EMA mixture; caps=d only)'if not A['exact_finite_sample_decomposition']else''));B.append(f"  {"":10s} W: PR/d={_fmt(E["pr_over_d"],".5f")} r99={E["rank99"]} cap={A["within_rank_cap"]} minλ={_fmt(E["min_eigenvalue"],".2e")} | B: PR/d={_fmt(F["pr_over_d"],".5f")} r99={F["rank99"]} cap={A["between_rank_cap"]} minλ={_fmt(F["min_eigenvalue"],".2e")}")
			elif A is not None:B.append(f"  {"":10s} sequence W/G=unknown (legacy/v2 或扁平行观测；不能用 B=C-W)")
		for key in('window_minus_ema_slow_mu_l2','ema_fast_minus_slow_mu_l2'):
			if key in C:B.append(f"  {key} = {C[key]:.4e}")
	B.append('\n* EMA n 是分数加权计数，不是独立 token/序列数。');B.append('rank99 是达到 99% 谱能量所需方向数；cap 是代数秩上界，不是实际有效秩。');G=[A for A in report['entries']for s in A['scales'].values()if not s.get('empty')and not s.get('finite',True)];B.append('(no non-finite memory_bank tensors)'if not G else f"*** {len(G)} non-finite slots ***");return'\n'.join(B)
def main(argv=None):
	B=argparse.ArgumentParser(description=__doc__);B.add_argument('ckpt',help='checkpoint 路径');B.add_argument('--json',dest='json_path',help='可选：保存机器可读完整审计');args=B.parse_args(argv);path=Path(args.ckpt)
	if not path.is_file():print(f"error: checkpoint 文件不存在: {path}",file=sys.stderr);return 1
	ck=torch.load(path,map_location='cpu',weights_only=False);C=ck.get('memory_bank');report={'ckpt':str(path),'step':ck.get('step'),'entry_count':0,'entries':[]}
	if C:
		A={}
		for D in C:
			if D.startswith('__bank__::'):continue
			mod,E,F=D.split('::',2);A.setdefault((mod,E),{})[F]=C[D]
		report['entry_count']=len(A);report['entries']=[audit_entry(mod,B,A[mod,B])for(mod,B)in sorted(A)]
	text=render(report);print(text)
	if args.json_path:Path(args.json_path).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
	return 0
if __name__=='__main__':sys.exit(main())