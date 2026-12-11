#!/usr/bin/env python3
'C194 read-only ridge-SNR diagnostics on paired pooled rows.\n\nCollects masked sequence means from online image/text Z, or reuses a small\n``--rows-in`` file.  For each n and lambda it reports the raw empirical PEIRA\nobjective on first-n rows and on disjoint n-row windows, plus permuted-pair\nnulls.  Small-n values are in-sample ridge scores, NOT held-out CCA, retrieval\naccuracy, unbiased SNR or evidence for a training update.\n';from __future__ import annotations;import argparse,hashlib,json,sys;from pathlib import Path;import torch;_REPO_ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(_REPO_ROOT))
try:from dev.peira_ridge import heldout_ridge_prediction, peira_objective
except ImportError:sys.path.insert(0,str(Path(__file__).resolve().parent));from peira_ridge import heldout_ridge_prediction, peira_objective
def collect_rows(ckpt,manifest,samples,seed,skip,step,repo_root=''):
	if repo_root:sys.path.append(str(Path(repo_root).resolve()))
	from data_prepare.hf_datasets import mixture_iterator as I;from inference.run import load_checkpoint as J;from model.encoder import masked_token_mean as C
	if not torch.cuda.is_available():raise SystemExit('checkpoint collection requires CUDA; use --rows-in on CPU')
	device=torch.device('cuda');model,cfg,tokenizer=J(ckpt,device);model.eval();D=json.loads(Path(manifest).read_text(encoding='utf-8'))
	if not D.get('eval'):raise SystemExit('manifest has no eval split')
	E=I(D['eval'],tokenizer,tokenizer.pad_id,cfg.text_len,cfg.image_size,seed=seed,shuffle_buffer=0,include_source=False,augment=False)
	for K in range(skip):next(E)
	B,F,G=[],[],set();H='requested_samples_reached';dtype=next(model.image_online.parameters()).dtype
	with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
		for K in range(samples):
			A,ids=next(E);key=hashlib.sha256(A.numpy().tobytes()).hexdigest(),hashlib.sha256(torch.as_tensor(ids).numpy().tobytes()).hexdigest()
			if key in G:H='first_content_repeat';break
			G.add(key);A=A.unsqueeze(0).to(device=device,dtype=dtype);ids=torch.as_tensor(ids).unsqueeze(0).to(device);L,M=model.image_online(A);N,O=model.text_online(ids,pad_id=tokenizer.pad_id);B.append(C(L.float(),M)[0].cpu());F.append(C(N.float(),O)[0].cpu())
	return{'u':torch.stack(B).float(),'v':torch.stack(F).float(),'ckpt':ckpt,'manifest':manifest,'checkpoint_step':step,'seed':seed,'skip':skip,'stop_reason':H,'n':len(B),'source':'online clean masked-token mean Z; eval; augment=False'}
def summarize(rows,ns,lambdas,permutations,seed):
	D,G=rows['u'].double(),rows['v'].double();E=D.shape[0];d=D.shape[1];J=torch.Generator().manual_seed(seed+194);report={'rows':{k:rows[k]for k in('ckpt','manifest','checkpoint_step','seed','skip','stop_reason','n','source')if k in rows},'scope':'in-sample raw ridge objective; not held-out CCA or retrieval','lambda_scale':'absolute after per-row mean-square normalization by n','results':[]}
	for n in ns:
		if n<=0 or n>E:continue
		u,v=D[:n],G[:n]
		for lam in lambdas:
			value,A=peira_objective(u,v,lam=lam,return_info=True);C=[]
			for P in range(permutations):
				K=torch.randperm(n,generator=J);L,M=peira_objective(u,v[K],lam=lam,return_info=True)
				if M['valid']:C.append(float(L))
			F=sum(C)/len(C)if C else None;N={'n':n,'lambda':lam,'loss':float(value),'loss_per_dim':float(value)/d,'trace_term':A.get('trace_term'),'trace_term_per_dim':A['trace_term']/d if A.get('trace_term')is not None else None,'regularizer':A.get('regularizer'),'mean_square_u':A.get('mean_square_u'),'mean_square_v':A.get('mean_square_v'),'valid':A.get('valid',False),'reason':A.get('reason'),'perm_mean':F,'perm_min':min(C)if C else None,'perm_max':max(C)if C else None,'paired_minus_perm_mean':float(value)-F if F is not None else None};report['results'].append(N)
	for n in ns:
		if n<=0 or n>E:continue
		count=E//n
		if count<=0:continue
		for lam in lambdas:
			B=[]
			for H in range(count):
				I=slice(H*n,(H+1)*n);O,A=peira_objective(D[I],G[I],lam=lam,return_info=True)
				if A['valid']:B.append(float(O))
			report['results'].append({'kind':'disjoint_window_mean','n':n,'lambda':lam,'windows':len(B),'loss_mean':sum(B)/len(B)if B else None,'loss_min':min(B)if B else None,'loss_max':max(B)if B else None})
	# Fixed first-half train / second-half test.  Raw (uncentered) ridge means
	# a common-mean predictor is included; permutations test pair specificity.
	report['heldout']=[]
	if E>=4:
		mid=E//2;u_tr,v_tr=D[:mid],G[:mid];u_te,v_te=D[mid:],G[mid:]
		for lam in lambdas:
			for direction in ('i2t','t2i'):
				if direction=='i2t':a,b,c,dv=u_tr,v_tr,u_te,v_te
				else:a,b,c,dv=v_tr,u_tr,v_te,u_te
				real=heldout_ridge_prediction(a,b,c,dv,lam=lam)
				null=[]
				for _ in range(permutations):
					perm=torch.randperm(c.shape[0],generator=J)
					cur=heldout_ridge_prediction(a,b,c[perm],dv,lam=lam)
					if cur.get('valid'):null.append(cur['relative_mse'])
				row={'direction':direction,'lambda':lam,'real':real,'perm_relative_mse_mean':sum(null)/len(null)if null else None,'perm_relative_mse_min':min(null)if null else None}
				report['heldout'].append(row)
	return report
def main(argv=None):
	p=argparse.ArgumentParser(description=__doc__);p.add_argument('ckpt',nargs='?');p.add_argument('manifest',nargs='?');p.add_argument('--rows-in');p.add_argument('--rows-out');p.add_argument('--output',required=True);p.add_argument('--samples',type=int,default=256);p.add_argument('--skip',type=int,default=0);p.add_argument('--seed',type=int,default=123);p.add_argument('--step',type=int);p.add_argument('--repo-root',default='');p.add_argument('--ns',default='1,4,16,64,256');p.add_argument('--lambdas',default='0.03,0.1,0.3,1.0');p.add_argument('--permutations',type=int,default=16);args=p.parse_args(argv)
	if args.rows_in:rows=torch.load(args.rows_in,map_location='cpu',weights_only=False)
	else:
		if not(args.ckpt and args.manifest):p.error('provide CKPT MANIFEST or --rows-in')
		rows=collect_rows(args.ckpt,args.manifest,args.samples,args.seed,args.skip,args.step,args.repo_root)
	if args.rows_out:Path(args.rows_out).parent.mkdir(parents=True,exist_ok=True);torch.save(rows,args.rows_out)
	ns=[int(x)for x in args.ns.split(',')if x.strip()];lambdas=[float(x)for x in args.lambdas.split(',')if x.strip()];report=summarize(rows,ns,lambdas,args.permutations,args.seed);Path(args.output).write_text(json.dumps(report,indent=2),encoding='utf-8');print('n_total={}'.format(rows['n']))
	for A in report['results']:
		if A.get('kind')=='disjoint_window_mean':continue
		B=A['paired_minus_perm_mean'];print('n={:3d} lam={:.3f} L={:+.5f} perm={} delta={} ms=({:.3f},{:.3f})'.format(A['n'],A['lambda'],A['loss'],'{:+.5f}'.format(A['perm_mean'])if A['perm_mean']is not None else'NA','{:+.5f}'.format(B)if B is not None else'NA',A['mean_square_u']or .0,A['mean_square_v']or .0))
	print('wrote {}'.format(args.output))
if __name__=='__main__':main()