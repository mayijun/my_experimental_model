"Frozen SigLIP teacher ridge probe: does JEPA pooled Z linearly retain teacher identity?\n\nFor each sample we pool JEPA Z at three depths (frontend, head, final) for image and\ntext, and read the frozen SigLIP towers' native pooler outputs from the same forward\npass.  We then fit ridge maps on a train split and report held-out:\n\n  self  : JEPA Z(m) -> teacher feature(m)\n  cross : JEPA Z(image) -> teacher feature(text), and vice versa\n\nHeld-out retrieval uses only same-space comparisons:\n  - predicted self feature vs true self teacher features\n  - predicted cross feature vs true other-modality teacher features\n  - native teacher image-vs-text retrieval (calibration)\n  - direct JEPA image-vs-text retrieval at each depth\n\nInterpretation:\n  high self R2/retrieval  -> teacher identity is linearly present in JEPA Z\n  high cross R2/retrieval -> paired other-modality teacher identity is present\n  high self but low direct cross -> identity present but unused by the current readout\n  low everywhere          -> identity is absent from the student representation\n\nTwo auxiliary readouts:\n  - pool_entropy: attention entropy of the ckpt's sample pool (only with\n    --sample-pooling model).  ~1.0 means the pooling is still near-uniform.\n  - sample_contrast_head: held-out retrieval through the ckpt's own contrast\n    projection head, with no probe fitting.  This measures whether the learned\n    alignment generalizes; it is not the frozen-teacher metric.\n\nRead-only: loads a checkpoint, never writes weights, and does not build\ntarget/anchor/decoder/velocity.  This is a linear decodability probe on a finite\nheld-out split; it is not semantic alignment, causal attribution, or token\ngrounding evidence.  Same-modality R2 can reward low-level appearance; the\ncross-target and direct-cross numbers are the alignment-relevant ones.\n\nExample:\n  python dev/probe_teacher_ridge.py CKPT MANIFEST --samples 512       --output /root/tf-logs/teacher_ridge.json\n";from __future__ import annotations;import argparse,json,sys;from pathlib import Path;import torch,torch.nn.functional as F;sys.path.insert(0,str(Path(__file__).resolve().parents[1]));from data_prepare.hf_datasets import mixture_iterator;from inference.run import load_checkpoint;from model.encoder import masked_token_mean;DEPTHS='embed','frontend','head','final';MODALITIES='image','text';POOLS='mean','std','max','last_valid'
def _pool(x,valid,pool_module=None,weights=None):
	if weights is not None and x.size(1)==weights.size(1):
		w=weights[0].float().to(x.device);w=w/w.sum().clamp_min(1e-12);B=(w.unsqueeze(-1)*x[0].float()).sum(dim=0);A=int((w>0).sum());ent=None
		if A>1:ent=float(-(w*w.clamp_min(1e-12).log()).sum()/torch.log(torch.tensor(float(A),device=w.device)))
		return B,ent
	if pool_module is not None and x.size(-1)==pool_module.dim:
		B,C=pool_module(x,valid,return_weights=True);w=C[0].float();A=int((w>0).sum());ent=None
		if A>1:ent=float(-(w*w.clamp_min(1e-12).log()).sum()/torch.log(torch.tensor(float(A),device=w.device)))
		return B[0].float(),ent
	return masked_token_mean(x.float(),valid)[0],None
def _standardize_fit(x):B=x.mean(dim=0);A=x.std(dim=0,unbiased=False);A=torch.where(A>1e-08,A,torch.ones_like(A));return B,A
def _ridge_predict(x_fit,y_fit,x_eval,lam):A,B=_standardize_fit(x_fit);C,D=_standardize_fit(y_fit);E=(x_fit-A)/B;G=(y_fit-C)/D;H=(x_eval-A)/B;I=E.t()@E;J=E.t()@G;K,F=torch.linalg.eigh(I);L=F@(F.t()@J/(K+float(lam)).unsqueeze(1));pred_std=H@L;pred=pred_std*D+C;return pred,pred_std,{'x_mean':A,'x_std':B,'y_mean':C,'y_std':D}
def _r2(pred_std,y_std):A=(pred_std-y_std).square().sum();B=y_std.square().sum().clamp_min(1e-12);return float(1.-A/B)
def _cos(pred,target):p=F.normalize(pred.float(),dim=1);t=F.normalize(target.float(),dim=1);return float((p*t).sum(dim=1).mean())
def _retrieval(q,k):
	C=F.normalize(q.float(),dim=1);D=F.normalize(k.float(),dim=1);A=C@D.t();n=A.size(0);labels=torch.arange(n)
	ci=int((A.argmax(dim=1)==labels).sum());ct=int((A.argmax(dim=0)==labels).sum());B=A.diag();other=(A.sum(dim=1)-B)/max(n-1,1)
	return{'n':int(n),'i2t_top1':ci/n,'t2i_top1':ct/n,'i2t_correct':ci,'t2i_correct':ct,'own_minus_other':float((B-other).mean()),'own_cos_mean':float(B.mean()),'other_cos_mean':float(other.mean())}
def _window_retrieval(q,k,size):
	n=int(q.size(0));size=int(size)
	if size<2 or n<size:return{'window':size,'n_windows':0,'i2t_top1':None,'t2i_top1':None,'own_minus_other':None}
	rows=[_retrieval(q[s:s+size],k[s:s+size])for s in range(0,n-size+1,size)];return{'window':size,'n_windows':len(rows),'i2t_top1':float(sum(A['i2t_top1']for A in rows)/len(rows)),'t2i_top1':float(sum(A['t2i_top1']for A in rows)/len(rows)),'own_minus_other':float(sum(A['own_minus_other']for A in rows)/len(rows))}
def _fit_choose_lambda(x_tr,y_tr,x_val,y_val,lambdas):
	A=None
	for lam in lambdas:
		E,pred_std,F=_ridge_predict(x_tr,y_tr,x_val,lam);C,D=_standardize_fit(y_tr);B=_r2(pred_std,(y_val-C)/D)
		if A is None or B>A['val_r2']:A={'lambda':float(lam),'val_r2':float(B)}
	return A['lambda'],A['val_r2']
def _ridge_report(x_tr,y_tr,x_val,y_val,x_te,y_te,lambdas):lam,E=_fit_choose_lambda(x_tr,y_tr,x_val,y_val,lambdas);x_fit=torch.cat([x_tr,x_val],dim=0);y_fit=torch.cat([y_tr,y_val],dim=0);F,G,B=_ridge_predict(x_fit,y_fit,x_fit,lam);del F;C,D=B['y_mean'],B['y_std'];H=(y_fit-C)/D;A,I,K=_ridge_predict(x_fit,y_fit,x_te,lam);J=(y_te-C)/D;return{'lambda':lam,'r2_train':_r2(G,H),'r2_val_selected':E,'r2_holdout':_r2(I,J),'cos_holdout':_cos(A,y_te),'retrieval':_retrieval(A,y_te)},A
def _split_indices(n,seed,train_frac=.6,val_frac=.2):
	D=torch.Generator().manual_seed(int(seed));C=torch.randperm(n,generator=D);A=int(round(train_frac*n));B=int(round(val_frac*n));A=max(A,1);B=max(B,1)
	if A+B>=n:A=max(1,n-2);B=1
	return C[:A],C[A:A+B],C[A+B:]
def _kernel_ridge_fit(x,y,lam,gamma):
	"""RBF kernel ridge in float64; centering is fit-only and applied to eval."""
	x=x.double();y=y.double();xm=x.mean(0);ym=y.mean(0);xc=x-xm;yc=y-ym
	sq=xc.square().sum(1);dist=(sq[:,None]+sq[None,:]-2*xc@xc.t()).clamp_min(0)
	k=torch.exp(-float(gamma)*dist)
	n=k.size(0);alpha=torch.linalg.solve(k+float(lam)*torch.eye(n,dtype=k.dtype,device=k.device),yc)
	return{'x_mean':xm,'y_mean':ym,'x_fit':xc,'alpha':alpha,'gamma':float(gamma),'lam':float(lam)}
def _kernel_ridge_predict(model,x):
	xc=x.double()-model['x_mean'];xf=model['x_fit']
	dist=(xc.square().sum(1)[:,None]+xf.square().sum(1)[None,:]-2*xc@xf.t()).clamp_min(0)
	k=torch.exp(-model['gamma']*dist)
	return (k@model['alpha']+model['y_mean']).float()
def _kernel_candidates(x_tr,y_tr,x_val,y_val,lambdas,gamma_factors,selection='r2'):
	best=None
	xm=x_tr.mean(0);scale=float((x_tr-xm).square().sum(1).median().clamp_min(1e-12))
	ym=y_tr.mean(0);ys=y_tr.std(0,unbiased=False).clamp_min(1e-8)
	for gamma_factor in gamma_factors:
		gamma=float(gamma_factor)/scale
		for lam in lambdas:
			m=_kernel_ridge_fit(x_tr,y_tr,lam,gamma);p=_kernel_ridge_predict(m,x_val)
			val_r2=_r2((p-ym)/ys,(y_val-ym)/ys)
			if selection=='centered_margin':
				score=_retrieval(p-ym,y_val-ym)['own_minus_other']
			else:
				score=val_r2
			if best is None or score>best['selection_score']:
				best={'lambda':float(lam),'gamma_factor':float(gamma_factor),'gamma':gamma,'distance_scale':scale,'val_r2':val_r2,'selection':selection,'selection_score':score}
	return best
def _rank_records(q,k):
	"""Per-row 1-based ranks for both retrieval directions (ties use >)."""
	a=F.normalize(q.float(),dim=1)@F.normalize(k.float(),dim=1).t();n=a.size(0)
	diag=a.diag();gt=(a>diag[:,None]).sum(1)+1
	gt_col=(a>diag[None,:]).sum(0)+1
	return{'i2t_rank':[int(v)for v in gt],'t2i_rank':[int(v)for v in gt_col]}
def _nonlinear_report(x_tr,y_tr,x_val,y_val,x_te,y_te,lambdas,gamma_factors,seeds,permutation_seed,train_sizes,selection='r2'):
	"""RBF ridge with target-permutation null and a train-size learning curve.

	The null permutes train+val targets and repeats validation selection, while
	the holdout inputs and true targets remain paired.  Real/null predictions are
	scored against the same true holdout bank.  Fit retrieval is a memorization
	diagnostic; only holdout improvement over null can support decodable identity.
	Learning-curve rows fit on train subsets only (no train+val refit), so their
	holdout trend is a data-budget diagnostic rather than a final fitted model.
	"""
	best=_kernel_candidates(x_tr,y_tr,x_val,y_val,lambdas,gamma_factors,selection)
	fit=torch.cat([x_tr,x_val],0);target=torch.cat([y_tr,y_val],0);n_tr=int(x_tr.size(0))
	ymean=target.mean(0);ystd=target.std(0,unbiased=False).clamp_min(1e-8)
	def metrics(pred_fit,pred_te,y_fit,with_records=False):
		out={'r2_train':_r2((pred_fit-ymean)/ystd,(y_fit-ymean)/ystd),'r2_holdout':_r2((pred_te-ymean)/ystd,(y_te-ymean)/ystd),'cos_holdout':_cos(pred_te,y_te),'fit_retrieval':_retrieval(pred_fit,y_fit),'holdout_retrieval':_retrieval(pred_te,y_te),'holdout_retrieval_centered':_retrieval(pred_te-ymean,y_te-ymean)}
		return out
	model=_kernel_ridge_fit(fit,target,best['lambda'],best['gamma'])
	pred_fit=_kernel_ridge_predict(model,fit);pred_te=_kernel_ridge_predict(model,x_te)
	out={'kind':'rbf_kernel_ridge','selected':best,**metrics(pred_fit,pred_te,target),'null':[],'learning_curve':[]}
	g=torch.Generator().manual_seed(int(permutation_seed))
	for seed in range(int(seeds)):
		perm=torch.randperm(target.size(0),generator=g);null_target=target[perm]
		null_best=_kernel_candidates(x_tr,null_target[:n_tr],x_val,null_target[n_tr:],lambdas,gamma_factors,selection)
		null_model=_kernel_ridge_fit(fit,null_target,null_best['lambda'],null_best['gamma'])
		null_fit=_kernel_ridge_predict(null_model,fit);null_te=_kernel_ridge_predict(null_model,x_te)
		out['null'].append({'seed':seed,'selected':null_best,**metrics(null_fit,null_te,null_target)})
	for size in sorted({int(s) for s in train_sizes if 4<=int(s)<n_tr}):
		xs=x_tr[:size];ys=y_tr[:size]
		sub_best=_kernel_candidates(xs,ys,x_val,y_val,lambdas,gamma_factors,selection)
		sub_model=_kernel_ridge_fit(xs,ys,sub_best['lambda'],sub_best['gamma'])
		sub_te=_kernel_ridge_predict(sub_model,x_te)
		sub_fit=_kernel_ridge_predict(sub_model,xs)
		out['learning_curve'].append({'n_train':size,'selected':sub_best,**metrics(sub_fit,sub_te,ys)})
	return out
def _token_pool(x,valid,kind):
	"""Training-free readout alternatives; padded rows are always excluded."""
	z=x.float();v=valid.to(device=z.device,dtype=torch.bool)
	if kind=='mean':return masked_token_mean(z,v)[0]
	if kind=='std':
		m=masked_token_mean(z,v);count=v.sum(1).clamp_min(1)
		var=((z-m[:,None]).square()*v.unsqueeze(-1)).sum(1)/count[:,None]
		return (var+1e-6).sqrt()[0]
	if kind=='max':
		mask=v.unsqueeze(-1);return z.masked_fill(~mask,float('-inf')).amax(1)[0]
	if kind=='last_valid':
		idx=(v.long().cumsum(1)*v).argmax(1)
		return z[0,idx[0]]
	raise ValueError(kind)
class _IdentityStage(torch.nn.Module):
	"""Eval-only bypass: return the input unchanged (accepts optional valid)."""
	def forward(self,x,valid=None,**kw):return x
def _stack(rows):return torch.stack([A.float().cpu()for A in rows],dim=0)
def main(argv=None):
	p=argparse.ArgumentParser(description=__doc__);p.add_argument('ckpt');p.add_argument('manifest');p.add_argument('--split',choices=['eval','train'],default='eval');p.add_argument('--samples',type=int,default=512);p.add_argument('--skip',type=int,default=0);p.add_argument('--seed',type=int,default=123);p.add_argument('--shuffle-buffer',type=int,default=0);p.add_argument('--ridge-lambdas',default='1e-3,1e-2,1e-1,1,10,100,1000,10000');p.add_argument('--sample-pooling',choices=['mean','model','teacher','global','pred'],default='mean',help='mean=token masked mean；model=ckpt 内样本级池化；teacher=冻结教师 pooler 的 token 权重；global=固定 JL 投影的教师 pooler 全局 token（§2.2.30）；pred=干净内容池化经ckpt 内 teacher_global_predictor（§2.2.32）');p.add_argument('--global-proj-seed',type=int,default=20261211,help='global 模式的固定投影种子（与训练默认一致）');p.add_argument('--eval-pt',default=None,help='固定导出 eval 集（dev/export_eval_set.py）；提供时忽略 manifest 流');p.add_argument('--nonlinear',type=int,default=0,help='1=额外运行 RBF 核 ridge 信息上限探针与置换对照；默认 0 保持原线性报告');p.add_argument('--kernel-lambdas',default='0.001,0.01,0.1,1,10');p.add_argument('--kernel-gamma-factors',default='0.1,0.3,1,3,10');p.add_argument('--kernel-null-seeds',type=int,default=3);p.add_argument('--kernel-learning-sizes',default='64,128,192');p.add_argument('--kernel-permutation-seed',type=int,default=20261212);p.add_argument('--kernel-selection',choices=['r2','centered_margin'],default='r2');p.add_argument('--split-seeds',default='123');p.add_argument('--token-pools',default='mean');p.add_argument('--kernel-targets',default='self,cross');p.add_argument('--external-test-start',type=int,default=-1,help='>=0 时，索引 [start,n) 只作外部测试；train/val/内部 holdout 仅用前 start 条');p.add_argument('--layer-filter',default='',help='逗号分隔的 modality:depth:pool 白名单，空=全部');p.add_argument('--feature-dump',default=None,help='可选 .pt：保存教师特征、长度和全部 mean 池化，供离线分析');p.add_argument('--bypass-stages',default='',help='eval-only 旁路：text:frontend,image:frontend,core（core 为共享核心，两模态同时旁路）');p.add_argument('--output',required=True);args=p.parse_args(argv)
	if not torch.cuda.is_available():raise SystemExit('该探针需要 CUDA（checkpoint 按 bf16 加载）')
	torch.backends.cuda.matmul.allow_tf32=False;device=torch.device('cuda');model,cfg,tokenizer=load_checkpoint(args.ckpt,device);model.eval();pad_id=tokenizer.pad_id;pool_module=getattr(model,'sample_pool',None)
	if args.sample_pooling=='model':
		if pool_module is None:raise SystemExit('--sample-pooling model 需要 ckpt 内含 sample_pool')
	else:pool_module=None
	if args.sample_pooling=='teacher':
		r=getattr(getattr(getattr(model.image_online,'patch_embed',None),'vision',None),'vision_model',None)
		if r is None or not hasattr(r,'head'):raise SystemExit('--sample-pooling teacher 需要 SigLIP 图像 attention pooler')
	O,S=model.image_online,model.text_online;s={'image':'siglip2','text':'siglip2_text'}
	for(name,enc)in(('image',O),('text',S)):
		if getattr(enc,'frontend_name','')!=s[name]:raise SystemExit(f"{name} 编码器前端不是 {s[name]}（实际 {enc.frontend_name!r}），该 checkpoint 没有可用的冻结 SigLIP teacher。")
	bypass={v.strip()for v in str(args.bypass_stages).split(',')if v.strip()}
	for mod,enc in (('image',O),('text',S)):
		if f'{mod}:frontend'in bypass:enc.frontend=_IdentityStage()
	if 'core'in bypass:O.core=_IdentityStage();S.core=_IdentityStage()
	C={};I=[]
	def t(name):
		def A(module,inputs,output):
			A=getattr(output,'pooler_output',None)
			if A is None:raise RuntimeError(f"{name} SigLIP 塔没有 pooler_output")
			C[name]=A.detach()
			if getattr(output,'last_hidden_state',None) is not None:C[name+'_tokens']=output.last_hidden_state.detach()
		return A
	def u(modality,depth):
		def A(module,inputs,output):
			if not torch.is_tensor(output):raise RuntimeError(f"{modality}.{depth} 输出不是 tensor")
			C[modality,depth]=output.detach()
		return A
	I.append(O.patch_embed.vision.register_forward_hook(t('teacher_image')));I.append(S.patch_embed.text.register_forward_hook(t('teacher_text')))
	for(modality,enc)in(('image',O),('text',S)):
		I.append(enc.patch_embed.register_forward_hook(u(modality,'embed')))
		I.append(enc.frontend.register_forward_hook(u(modality,'frontend')))
		I.append(enc.head.register_forward_hook(u(modality,'head')))
	if args.sample_pooling=='teacher':
		AC=O.patch_embed.vision.vision_model.head
		def AD(module,inputs):
			A=inputs[0];B=module.probe.repeat(A.size(0),1,1)
			with torch.no_grad():E,D=module.attention(B,A,A,need_weights=True,average_attn_weights=True)
			C['teacher_attn_image']=D[:,0,:].detach()
		I.append(AC.register_forward_pre_hook(AD))
	if args.eval_pt:
		from dev.common.eval_set import load_fixed_eval
		images,text_ids,_caps,_meta=load_fixed_eval(args.eval_pt);n_total=int(images.size(0));v=None
	else:
		manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
		if args.split not in manifest or not manifest[args.split]:raise SystemExit(f"manifest 缺少非空 split={args.split!r}")
		v=mixture_iterator(manifest[args.split],tokenizer,pad_id,cfg.text_len,cfg.image_size,seed=args.seed,shuffle_buffer=args.shuffle_buffer,include_source=False,augment=False)
		for T in range(args.skip):next(v)
		n_total=int(args.samples)
	pools=[p.strip() for p in str(args.token_pools).split(',') if p.strip()]
	if any(p not in POOLS for p in pools):
		raise SystemExit(f'--token-pools 只支持 {POOLS}')
	rows={f"{m}:{d}:{p}":[]for m in MODALITIES for d in DEPTHS for p in pools};c={f"{m}:{d}":[]for m in MODALITIES for d in DEPTHS};J={'image':[],'text':[]};TR={'image':[],'text':[]};U=None;w=0;text_lengths=[]
	with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
		for T in range(min(int(args.samples),n_total)):
			if v is not None:
				d,ids=next(v)
			else:
				d=images[T].float()/255.0;ids=text_ids[T]
			d=d.unsqueeze(0).to(device=device,dtype=torch.float32);ids=torch.as_tensor(ids,dtype=torch.long).unsqueeze(0).to(device);K=ids!=pad_id
			if int(K.sum())==0:w+=1;continue
			C.clear();AE,y=O(d);AF,K=S(ids,pad_id=pad_id);text_lengths.append(int(K.sum()))
			if'teacher_image'not in C or'teacher_text'not in C:raise RuntimeError('未捕获到 SigLIP teacher pooler 输出；请检查前端类型')
			z=e=None
			if args.sample_pooling=='teacher':z=C.get('teacher_attn_image');idx=(K.sum(dim=1)-1).clamp_min(0);e=torch.zeros_like(K,dtype=torch.float32);e.scatter_(1,idx.unsqueeze(1),1.)
			if args.sample_pooling=='global'and U is None:A0=int(C['teacher_image'].size(-1));AG=torch.Generator(device='cpu').manual_seed(args.global_proj_seed);q,T=torch.linalg.qr(torch.randn(A0,int(cfg.dim),generator=AG,dtype=torch.float64));U=(q.float().t()*(A0/int(cfg.dim))**.5).to(device)
			for depth in DEPTHS:
				if depth=='final':f,g=AE,AF
				else:f=C['image',depth];g=C['text',depth]
				if args.sample_pooling=='global'and depth=='final':
					AH=F.layer_norm(C['teacher_image'][0].float()@U.t(),(int(cfg.dim),));AI=F.layer_norm(C['teacher_text'][0].float()@U.t(),(int(cfg.dim),))
					for pool_name in pools:rows[f'image:{depth}:{pool_name}'].append(AH.cpu());rows[f'text:{depth}:{pool_name}'].append(AI.cpu())
					continue
				if args.sample_pooling=='pred'and depth=='final':
					V=getattr(model,'teacher_global_predictor',None)
					if V is None:raise SystemExit('--sample-pooling pred 需要 ckpt 内的 predictor')
					A1=next(V.parameters()).dtype;D=masked_token_mean(f.float(),y)[0];E=masked_token_mean(g.float(),K)[0]
					with torch.no_grad():P=V(D.to(A1).unsqueeze(0))[0].float().cpu();W=V(E.to(A1).unsqueeze(0))[0].float().cpu()
					for pool_name in pools:rows[f'image:{depth}:{pool_name}'].append(P);rows[f'text:{depth}:{pool_name}'].append(W)
					continue
				if args.sample_pooling!='mean' or pools!=['mean']:
					for pool_name in pools:
						rows[f'image:{depth}:{pool_name}'].append(_token_pool(f,y,pool_name).cpu())
						rows[f'text:{depth}:{pool_name}'].append(_token_pool(g,K,pool_name).cpu())
					continue
				AJ,A2=_pool(f,y,pool_module,weights=z);AK,A3=_pool(g,K,pool_module,weights=e);rows[f'image:{depth}:mean'].append(AJ);rows[f'text:{depth}:mean'].append(AK)
				if A2 is not None:c[f"image:{depth}"].append(A2)
				if A3 is not None:c[f"text:{depth}"].append(A3)
			J['image'].append(C['teacher_image'].float()[0].cpu());J['text'].append(C['teacher_text'].float()[0].cpu())
			if getattr(model,'token_readout_image',None) is not None and 'teacher_image_tokens'in C and 'teacher_text_tokens'in C:
				with torch.no_grad():
					TR['image'].append(model.token_readout_image(C['teacher_image_tokens'][0:1].float(),y).detach().cpu()[0])
					TR['text'].append(model.token_readout_text(C['teacher_text_tokens'][0:1].float(),K).detach().cpu()[0])
	for h in I:h.remove()
	if args.feature_dump:
		dump={'teacher_image':_stack(J['image']),'teacher_text':_stack(J['text']),'text_length':torch.tensor(text_lengths,dtype=torch.long)}
		for m in MODALITIES:
			for d in DEPTHS:
				key=f'{m}:{d}:mean'
				if key in rows:dump[f'{m}_{d}_mean']=_stack(rows[key])
		Path(args.feature_dump).parent.mkdir(parents=True,exist_ok=True)
		torch.save(dump,args.feature_dump)
	n=len(J['image'])
	if len(J['text'])!=n or any(len(v)!=n for v in rows.values()):raise RuntimeError(f'样本数不一致，探针内部状态损坏 n={n} '+str({k:len(v) for k,v in rows.items() if len(v)!=n}))
	if n<60:raise SystemExit(f"有效样本只有 {n}，至少需要 60 才能做 train/val/holdout 切分")
	lambdas=[float(x)for x in str(args.ridge_lambdas).split(',')if x.strip()]
	if not lambdas:raise SystemExit('--ridge-lambdas 不能为空')
	fit_n_for_split=int(args.external_test_start) if int(args.external_test_start)>=0 else n
	G,Q,B=_split_indices(fit_n_for_split,args.seed);R={k:_stack(v)for(k,v)in rows.items()};X,Y=_stack(J['image']),_stack(J['text']);A4={'image':X,'text':Y};A5={}
	for(key,L)in c.items():A5[key]=None if not L else{'n':len(L),'entropy_mean':float(sum(L)/len(L)),'entropy_min':float(min(L)),'entropy_max':float(max(L))}
	Rg=getattr(model,'teacher_global_proj',None);A11=None
	if Rg is None:
		th=int(X.size(1));ggen=torch.Generator(device='cpu').manual_seed(int(getattr(cfg,'teacher_global_token_seed',20261211)));gq,_=torch.linalg.qr(torch.randn(th,int(cfg.dim),generator=ggen,dtype=torch.float64));Rg=(gq.float().t()*(th/int(cfg.dim))**0.5).to(device)
	if Rg is not None:
		dim=int(cfg.dim)
		with torch.no_grad():
			Gi=F.layer_norm(_stack(J['image']).to(device)@Rg.float().t(),(dim,)).cpu();Gt=F.layer_norm(_stack(J['text']).to(device)@Rg.float().t(),(dim,)).cpu()
			Ci=_stack(rows['image:final:mean']);Ct=_stack(rows['text:final:mean'])
			Hw={}
			for w in (0.0,0.5,1.0):
				Hi=torch.cat([F.normalize(Gi,dim=-1),w*F.normalize(Ci,dim=-1)],dim=1);Ht=torch.cat([F.normalize(Gt,dim=-1),w*F.normalize(Ct,dim=-1)],dim=1)
				Hw[str(w)]={'all':_retrieval(Hi,Ht),'train':_retrieval(Hi[G],Ht[G]),'holdout':_retrieval(Hi[B],Ht[B])}
			A11={'g_only':{'all':_retrieval(Gi,Gt),'holdout':_retrieval(Gi[B],Gt[B])},'weights':Hw,'boundary':'hybrid=[normalize(g); w*normalize(内容池化)]；g 来自冻结教师 pooler 经固定 JL，内容来自 ckpt 的 masked mean。只读检索，不训练；内容项不进入 JEPA/decoder。'}
	head3=getattr(model,'frozen_bank_head',None);A12=None
	if head3 is not None:
		Z3=next(head3.parameters()).dtype
		with torch.no_grad():
			Qi=head3.project(X.to(device).to(Z3),'image').float();Qt=head3.project(Y.to(device).to(Z3),'text').float()
			qi=model.frozen_bank_queue_image.snapshot().to(device);qt=model.frozen_bank_queue_text.snapshot().to(device)
			if qi.numel():Qi=Qi-head3.project(qi.to(Z3),'image').float().mean(0,keepdim=True)
			if qt.numel():Qt=Qt-head3.project(qt.to(Z3),'text').float().mean(0,keepdim=True)
			Qi=F.normalize(Qi,dim=-1);Qt=F.normalize(Qt,dim=-1);Qi=Qi.cpu();Qt=Qt.cpu()
		A12={'kind':head3.kind,'shared':bool(head3.shared),'all':_retrieval(Qi,Qt),'train':_retrieval(Qi[G],Qt[G]),'holdout':_retrieval(Qi[B],Qt[B]),'boundary':'P0 冻结教师 pooled 特征经 ckpt 内 frozen_bank_head 投影；只训头、不回传 encoder；只读检索。'}
	head=getattr(model,'sample_contrast',None);A6=None
	if head is not None:
		Z=next(head.parameters()).dtype;D=_stack(rows['image:final:mean']).to(device);E=_stack(rows['text:final:mean']).to(device);A7=bool(getattr(cfg,'sample_contrast_center',False));i=0
		with torch.no_grad():
			D=head.project(D.to(Z),'image').float();E=head.project(E.to(Z),'text').float()
			if A7:
				j=A8=None;P=getattr(model,'sample_queue_image',None);W=getattr(model,'sample_queue_text',None)
				if P is not None and W is not None:
					i=int(P.size.item())
					if i>=2:j=head.project(P.snapshot().to(device).to(Z),'image').float().mean(0,keepdim=True);A8=head.project(W.snapshot().to(device).to(Z),'text').float().mean(0,keepdim=True)
				if j is not None:D=D-j;E=E-A8
			D=D.cpu();E=E.cpu()
		H=torch.sort(B).values;A6={'kind':head.kind,'shared':bool(head.shared),'proj_dim':int(D.size(1)),'center':A7,'queue_rows':int(i),'all':_retrieval(D,E),'train':_retrieval(D[G],E[G]),'holdout':_retrieval(D[B],E[B]),'holdout_windows':[_window_retrieval(D[H],E[H],size)for size in(2,4,8,16)],'boundary':'检索直接在 ckpt 内的 sample_contrast 投影头输出上计算，不经过任何探针拟合。它检验学到的对齐是否泛化到未见配对；头空间命中不等于冻结 teacher 空间对齐或语义 grounding。'}
	head2=getattr(model,'teacher_key_head',None);A10=None
	if head2 is not None and getattr(model,'teacher_global_proj',None) is not None:
		Z2=next(head2.parameters()).dtype;Rg=getattr(model,'teacher_global_proj').float();dim=int(cfg.dim)
		with torch.no_grad():
			D2=head2.project(_stack(rows['image:final:mean']).to(device).to(Z2),'image').float();E2=head2.project(_stack(rows['text:final:mean']).to(device).to(Z2),'text').float()
			GI=F.layer_norm(_stack(J['image']).to(device)@Rg.t(),(dim,));GT=F.layer_norm(_stack(J['text']).to(device)@Rg.t(),(dim,))
			if bool(getattr(cfg,'teacher_key_contrast_center',True)):
				qi=getattr(model,'teacher_key_q_queue_image',None);qt=getattr(model,'teacher_key_q_queue_text',None);ki=getattr(model,'teacher_key_queue_image',None);kt=getattr(model,'teacher_key_queue_text',None)
				if qi is not None and int(qi.size.item())>=2:D2=D2-qi.snapshot().to(device).float().mean(0,keepdim=True)
				if qt is not None and int(qt.size.item())>=2:E2=E2-qt.snapshot().to(device).float().mean(0,keepdim=True)
				if ki is not None and int(ki.size.item())>=2:GI=GI-ki.snapshot().to(device).float().mean(0,keepdim=True)
				if kt is not None and int(kt.size.item())>=2:GT=GT-kt.snapshot().to(device).float().mean(0,keepdim=True)
			D2=F.normalize(D2,dim=-1);E2=F.normalize(E2,dim=-1);GI=F.normalize(GI,dim=-1);GT=F.normalize(GT,dim=-1);D2=D2.cpu();E2=E2.cpu();GI=GI.cpu();GT=GT.cpu()
		A10={'kind':head2.kind,'shared':bool(head2.shared),'center':bool(getattr(cfg,'teacher_key_contrast_center',True)),'all':{'i2t':_retrieval(D2,GT),'t2i':_retrieval(E2,GI)},'holdout':{'i2t':_retrieval(D2[B],GT[B]),'t2i':_retrieval(E2[B],GI[B])},'boundary':'教师 key 空间检索：query 由内容池化经 ckpt 内 teacher_key_head 投影，key 是冻结教师 g=LN(R t_pooler)；不经过探针拟合。头空间命中不等于内容 Z 线性可解码或语义 grounding。'}
	A13=None
	if TR['image'] and getattr(model,'teacher_global_proj',None) is not None:
		with torch.no_grad():
			Rg=getattr(model,'teacher_global_proj').float();dim=int(cfg.dim)
			D3=_stack(TR['image']).to(device).float();E3=_stack(TR['text']).to(device).float()
			GI=F.layer_norm(_stack(J['image']).to(device)@Rg.t(),(dim,));GT=F.layer_norm(_stack(J['text']).to(device)@Rg.t(),(dim,))
			if bool(getattr(cfg,'teacher_key_contrast_center',True)):
				qi=getattr(model,'teacher_key_q_queue_image',None);qt=getattr(model,'teacher_key_q_queue_text',None);ki=getattr(model,'teacher_key_queue_image',None);kt=getattr(model,'teacher_key_queue_text',None)
				if qi is not None and int(qi.size.item())>=2:D3=D3-qi.snapshot().to(device).float().mean(0,keepdim=True)
				if qt is not None and int(qt.size.item())>=2:E3=E3-qt.snapshot().to(device).float().mean(0,keepdim=True)
				if ki is not None and int(ki.size.item())>=2:GI=GI-ki.snapshot().to(device).float().mean(0,keepdim=True)
				if kt is not None and int(kt.size.item())>=2:GT=GT-kt.snapshot().to(device).float().mean(0,keepdim=True)
			D3=F.normalize(D3,dim=-1);E3=F.normalize(E3,dim=-1);GI=F.normalize(GI,dim=-1);GT=F.normalize(GT,dim=-1);D3=D3.cpu();E3=E3.cpu();GI=GI.cpu();GT=GT.cpu()
		A13={'kind':'token_readout','center':bool(getattr(cfg,'teacher_key_contrast_center',True)),'all':{'i2t':_retrieval(D3,GT),'t2i':_retrieval(E3,GI)},'holdout':{'i2t':_retrieval(D3[B],GT[B]),'t2i':_retrieval(E3[B],GI[B])},'boundary':'token readout 空间检索：query 由冻结教师 token 经 ckpt 内 TokenIdentityReadout 读出，key 是冻结教师 g=LN(R t_pooler)；不经过探针拟合。读出读取的是教师 token，不是共享 core 输出；不证明 encoder 核心对齐。'}
	a=getattr(model,'native_pool_image',None);k=getattr(model,'native_pool_text',None);A9=None
	if a is not None and k is not None:
		AA=next(a.parameters()).dtype
		with torch.no_grad():b=a(_stack(rows['image:final:mean']).to(device).to(AA)).float().cpu();l=k(_stack(rows['text:final:mean']).to(device).to(AA)).float().cpu()
		AB=torch.sort(B).values;A9={'shared':a is k,'out_dim':int(b.size(1)),'all':_retrieval(b,l),'holdout':_retrieval(b[B],l[B]),'holdout_windows':[_window_retrieval(b[AB],l[AB],size)for size in(2,4,8,16)],'boundary':'适配器空间检索：不经过任何探针拟合，但适配器本身由同模态教师余弦训练。共享适配器时跨模态余弦继承教师；分开适配器不能。'}
	report={'kind':'teacher_ridge_probe','ckpt':str(args.ckpt),'manifest':str(args.manifest),'split':args.split,'seed':int(args.seed),'skip':int(args.skip),'requested_samples':int(args.samples),'valid_samples':int(n),'skipped_empty_text':int(w),'split_sizes':{'train':int(G.numel()),'val':int(Q.numel()),'holdout':int(B.numel())},'depths':list(DEPTHS),'token_pools':pools,'split_seeds':[int(v)for v in str(args.split_seeds).split(',')if v.strip()],'kernel_selection':args.kernel_selection,'sample_pooling':args.sample_pooling,'nonlinear_enabled':bool(args.nonlinear),'pool_entropy':A5,'sample_contrast_head':A6,'teacher_key_head':A10,'token_readout':A13,'sample_adapter':A9,'hybrid':A11,'frozen_bank':A12,'teacher':{'source':'frozen SigLIP towers inside the checkpoint frontends','image_model':getattr(cfg,'siglip2_model',None),'text_model':getattr(cfg,'siglip2_text_model',None),'image_dim':int(X.size(1)),'text_dim':int(Y.size(1))},'modalities':{},'jepa_direct_cross':{},'teacher_native_cross':{},'teacher_cross_windows':[],'jepa_direct_cross_windows':{},'boundary':'Linearly decodable teacher identity on a finite held-out split. Ridge is fit on pooled clean JEPA Z and evaluated on frozen SigLIP pooler features. Same-modality R2 can reflect low-level appearance; cross-target and direct-cross retrieval are the alignment-relevant numbers. Not a semantic label, causal attribution, or token-grounding proof; no weights are modified.'}
	def A(x,idx):return x[idx]
	kl=[float(v)for v in str(args.kernel_lambdas).split(',')if v.strip()]
	gf=[float(v)for v in str(args.kernel_gamma_factors).split(',')if v.strip()]
	sizes=[int(v)for v in str(args.kernel_learning_sizes).split(',')if v.strip()]
	split_seeds=[int(v)for v in str(args.split_seeds).split(',')if v.strip()]
	kernel_targets={v.strip() for v in str(args.kernel_targets).split(',') if v.strip()}
	if not kernel_targets<= {'self','cross'}:raise SystemExit('--kernel-targets 只支持 self,cross')
	ext_start=int(args.external_test_start);ext_idx=None;fit_n=n
	if ext_start>=0:
		if not 60<=ext_start<n:raise SystemExit('--external-test-start 必须位于 [60,n)')
		fit_n=ext_start;ext_idx=torch.arange(ext_start,n)
	splits={seed:_split_indices(fit_n,seed) for seed in split_seeds}
	layer_filter={v.strip() for v in str(args.layer_filter).split(',') if v.strip()}
	for modality in MODALITIES:
		other='text'if modality=='image'else'image';report['modalities'][modality]={}
		for depth in DEPTHS:
			for pool_name in pools:
				layer_key=f'{modality}:{depth}:{pool_name}'
				if layer_filter and layer_key not in layer_filter:continue
				x=R[f"{modality}:{depth}:{pool_name}"];m=A4[modality];o=A4[other]
				AL,T=_ridge_report(A(x,G),A(m,G),A(x,Q),A(m,Q),A(x,B),A(m,B),lambdas)
				AM,T=_ridge_report(A(x,G),A(o,G),A(x,Q),A(o,Q),A(x,B),A(o,B),lambdas)
				entry={'dim':int(x.size(1)),'pool':pool_name,'self_target':f"teacher_{modality}",'cross_target':f"teacher_{other}",'self':AL,'cross':AM,'split_replicates':[]}
				if args.nonlinear:
					if 'self' in kernel_targets:
						entry['self_rbf']=_nonlinear_report(A(x,G),A(m,G),A(x,Q),A(m,Q),A(x,B),A(m,B),kl,gf,int(args.kernel_null_seeds),int(args.kernel_permutation_seed),sizes,args.kernel_selection)
					if 'cross' in kernel_targets:
						entry['cross_rbf']=_nonlinear_report(A(x,G),A(o,G),A(x,Q),A(o,Q),A(x,B),A(o,B),kl,gf,int(args.kernel_null_seeds),int(args.kernel_permutation_seed),sizes,args.kernel_selection)
						for seed in split_seeds[1:]:
							tr,va,te=splits[seed]
							entry['split_replicates'].append({'seed':seed,'cross_rbf':_nonlinear_report(A(x,tr),A(o,tr),A(x,va),A(o,va),A(x,te),A(o,te),kl,gf,int(args.kernel_null_seeds),int(args.kernel_permutation_seed)+seed,sizes,args.kernel_selection)})
					if ext_idx is not None:
						entry['external_cross_rbf']=_nonlinear_report(A(x,G),A(o,G),A(x,Q),A(o,Q),A(x,ext_idx),A(o,ext_idx),kl,gf,int(args.kernel_null_seeds),int(args.kernel_permutation_seed)+991,sizes,args.kernel_selection)
				report['modalities'][modality][depth+':'+pool_name]=entry
	for depth in DEPTHS:
		M=A(R[f"image:{depth}:mean"],B);N=A(R[f"text:{depth}:mean"],B)
		if M.size(1)!=N.size(1):report['jepa_direct_cross'][depth]={'skipped':f"dim mismatch {M.size(1)} vs {N.size(1)}"};continue
		report['jepa_direct_cross'][depth]=_retrieval(M,N)
	report['teacher_native_cross']=_retrieval(A(X,B),A(Y,B))
	if ext_idx is not None:report['teacher_native_external']=_retrieval(A(X,ext_idx),A(Y,ext_idx))
	H=torch.sort(B).values;AN=A(X,H);AO=A(Y,H)
	for size in(2,4,8,16):report['teacher_cross_windows'].append(_window_retrieval(AN,AO,size))
	for depth in DEPTHS:
		M=A(R[f"image:{depth}:mean"],H);N=A(R[f"text:{depth}:mean"],H)
		if M.size(1)!=N.size(1):report['jepa_direct_cross_windows'][depth]={'dim_mismatch':True};continue
		report['jepa_direct_cross_windows'][depth]=[_window_retrieval(M,N,size)for size in(2,4,8,16)]
	Path(args.output).write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()