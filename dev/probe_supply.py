'Read-only layer supply/transmission audit for any checkpoint and paired data.\n\nUsage:\n  PYTHONPATH=. python dev/probe_supply.py CKPT MANIFEST --samples 32       --split eval --output /tmp/supply.json\n\nTwo sample units are always kept separate:\n- token rows: valid positions, including within-sequence variation;\n- sequence rows: one masked mean per paired image/text sequence.\n\nTransmission uses paired rows only.  It is a finite-sample linear association\nproxy, not a full Jacobian, nonlinear-information or semantic-causality test.\n';from __future__ import annotations;import argparse,hashlib,json,os,re,sys;from pathlib import Path;import torch;sys.path.insert(0,str(Path(__file__).resolve().parents[1]));from data_prepare.hf_datasets import mixture_iterator;from inference.run import load_checkpoint;from model.encoder import masked_token_mean
try:from common.stats import crossfit_transmission,representation_geometry
except ImportError:from dev.common.stats import crossfit_transmission,representation_geometry
LAYERS='teacher_raw','embed','frontend','frontend_norm','head','core','pooled','contrast','contrast_norm'
def _json(x):
	if isinstance(x,dict):return{str(k):_json(v)for(k,v)in x.items()}
	if isinstance(x,(list,tuple)):return[_json(v)for v in x]
	if isinstance(x,float)and not torch.isfinite(torch.tensor(x)):return None
	return x
def main(argv=None):
	p=argparse.ArgumentParser(description=__doc__);p.add_argument('ckpt');p.add_argument('manifest');p.add_argument('--samples',type=int,default=32);p.add_argument('--allow-repeat',action='store_true',help='allow repeated stream epochs; default stops at first content repeat');p.add_argument('--skip',type=int,default=0);p.add_argument('--seed',type=int,default=123);p.add_argument('--shuffle-buffer',type=int,default=0);p.add_argument('--split',choices=['eval','train'],default='eval');p.add_argument('--ridge',type=float,default=.01);p.add_argument('--gamma',type=float,default=9.);p.add_argument('--permutations',type=int,default=2);p.add_argument('--folds',type=int,default=4);p.add_argument('--modes',type=int,default=8);p.add_argument('--output',required=True);p.add_argument('--step',type=int,default=None,help='optional checkpoint step for report traceability');p.add_argument('--repo-root',default='',help='remote staging root when script is outside dev/');args=p.parse_args(argv)
	if args.repo_root:sys.path.append(os.path.abspath(args.repo_root))
	device=torch.device('cuda'if torch.cuda.is_available()else'cpu')
	if device.type!='cuda':raise SystemExit('this checkpoint probe currently requires CUDA')
	model,cfg,tokenizer=load_checkpoint(args.ckpt,device);model.eval();manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
	if not manifest.get(args.split):raise SystemExit(f"manifest has no non-empty split={args.split}")
	S=mixture_iterator(manifest[args.split],tokenizer,tokenizer.pad_id,cfg.text_len,cfg.image_size,seed=args.seed,shuffle_buffer=args.shuffle_buffer,include_source=False,augment=False)
	for q in range(args.skip):next(S)
	L={};B=[]
	def D(modality,layer):
		def A(_module,_inputs,output):
			value=output
			if hasattr(value,'last_hidden_state'):value=value.last_hidden_state
			if hasattr(value,'hidden_states')and not torch.is_tensor(value):value=value.hidden_states[-1]
			if isinstance(value,(tuple,list)):value=value[0]
			if not torch.is_tensor(value):raise RuntimeError(f"cannot capture {modality}.{layer}: {type(value)}")
			L[modality,layer]=value.detach()
		return A
	for(modality,enc)in(('image',model.image_online),('text',model.text_online)):
		B.append(enc.patch_embed.register_forward_hook(D(modality,'embed')));T=getattr(enc.patch_embed,'vision',None)or getattr(enc.patch_embed,'text',None)
		if T is not None:B.append(T.register_forward_hook(D(modality,'teacher_raw')))
		B.append(enc.frontend.register_forward_hook(D(modality,'frontend')));B.append(enc.frontend.norm.register_forward_hook(D(modality,'frontend_norm')))
		for(U,b)in enumerate(enc.frontend.blocks):B.append(b.register_forward_hook(D(modality,f"frontend_block{U}")))
		B.append(enc.head.register_forward_hook(D(modality,'head')))
	E=set(LAYERS)
	for(modality,enc)in(('image',model.image_online),('text',model.text_online)):
		if getattr(enc.patch_embed,'vision',None)is not None or getattr(enc.patch_embed,'text',None)is not None:E.add('teacher_raw')
		E.add('frontend_norm');E.update(f"frontend_block{i}"for i in range(len(enc.frontend.blocks)))
	rows={(m,layer):[]for m in('image','text')for layer in E};V={'image':[],'text':[]};M=0;H=set();W=0;N='requested_samples_reached';c=next(model.image_online.parameters()).dtype
	try:
		with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
			for U in range(int(args.samples)):
				I,ids=next(S);X=hashlib.sha256(I.detach().cpu().numpy().tobytes()).hexdigest(),hashlib.sha256(torch.as_tensor(ids).cpu().numpy().tobytes()).hexdigest()
				if X in H and not args.allow_repeat:N='first_content_repeat_epoch_end';W=1;break
				H.add(X);I=I.unsqueeze(0).to(device=device,dtype=c);ids=torch.as_tensor(ids,dtype=torch.long).unsqueeze(0).to(device);O=ids!=tokenizer.pad_id
				if int(O.sum())<2:M+=1;continue
				L.clear();d,e=model.image_online(I);f,O=model.text_online(ids,pad_id=tokenizer.pad_id)
				for(modality,z,valid)in(('image',d,e),('text',f,O)):
					V[modality].append(valid[0].detach().cpu());rows[modality,'core'].append(z[0].float().cpu());Y=masked_token_mean(z.float(),valid)[0].cpu();rows[modality,'pooled'].append(Y)
					if model.sample_contrast is not None:Z=model.sample_contrast.project(Y.to(next(model.sample_contrast.parameters()).dtype),modality);rows[modality,'contrast'].append(Z[0].float().cpu());rows[modality,'contrast_norm'].append(torch.nn.functional.normalize(Z.float(),dim=-1)[0].cpu())
					for(layer,g)in L.items():
						if layer[0]!=modality:continue
						x=g.float()
						if x.ndim!=3 or x.shape[1]!=valid.shape[1]:raise RuntimeError(f"{modality}.{layer} has shape {tuple(x.shape)}, expected token length {valid.shape[1]}")
						rows[modality,layer[1]].append(x[0].cpu())
	finally:
		for i in B:i.remove()
	j='token_spectral_weight','token_spectral','spectral_reg','escape_loss_weight','higher_order_weight','token_trace_norm_weight','token_corr_weight','token_within_weight','sample_contrast_weight','sample_anticollapse_weight','sample_window_weight','sample_contrast_proj_dim','sample_contrast_head_kind','sample_contrast_key_source','token_center_anchor_weight','token_frontend_center_anchor_weight','gram_anchor_weight','paired_hsic_weight','paired_contrast_weight','cross_weight','cross_txt_weight','native_pool_distill_weight','native_pool_residual_weight','dim','hidden_dim','frontend_depth','core_depth','share_trunk';report={'kind':'layer_supply_transmission_readonly','checkpoint_step':args.step,'loss_config':{key:getattr(cfg,key)for key in j if hasattr(cfg,key)},'ckpt':args.ckpt,'manifest':args.manifest,'split':args.split,'samples_requested':args.samples,'samples_used':len(rows['image','core']),'samples_skipped_short_text':M,'unique_content_pairs_seen':len(H),'repeat_stop_count':W,'stop_reason':N,'allow_repeat':bool(args.allow_repeat),'skip':args.skip,'seed':args.seed,'augment':False,'ridge':args.ridge,'gamma':args.gamma,'scope':{'token_rows':'all valid positions; includes within-sequence variation; N is not independent samples','sequence_rows':'one masked mean per sequence; G sequences imply rank <= G-1','transmission':'paired finite-sample ridge-linear association; not full Jacobian or nonlinear information','teacher':'teacher_raw is the frozen tower last_hidden_state when available; embed includes the trainable connector after it'},'layers':{},'transmission':{}};C={}
	for modality in('image','text'):
		for layer in sorted(E):
			J=rows.get((modality,layer),[])
			if not J:continue
			if layer in('pooled','contrast','contrast_norm'):P=torch.stack(J,dim=0).double();tok=None
			else:a=V[modality];k=layer in{'teacher_raw','embed','frontend','frontend_norm','head','core'};tok=torch.cat([v[torch.as_tensor(m,dtype=torch.bool)]for(v,m)in zip(J,a)],dim=0).double()if k else None;P=torch.stack([v[torch.as_tensor(m,dtype=torch.bool)].double().mean(dim=0)for(v,m)in zip(J,a)],dim=0)
			if tok is not None:C[modality,layer,'token']=tok;report['layers'][f"{modality}:{layer}:token"]=representation_geometry(tok,gamma=args.gamma)
			C[modality,layer,'sequence']=P;report['layers'][f"{modality}:{layer}:sequence"]=representation_geometry(P,gamma=args.gamma)
	l={('teacher_raw','embed'),('embed','frontend'),('frontend','head'),('head','core'),('frontend','core'),('pooled','contrast'),('pooled','contrast_norm')}
	for modality in('image','text'):
		m=sorted({layer for(m,layer,A)in C if m==modality});F=set(l);G=sorted((x for x in m if re.fullmatch('frontend_block\\d+',x)),key=lambda x:int(x.rsplit('block',1)[1]))
		for(A,K)in zip(G,G[1:]):F.add((A,K))
		if G:F.add(('embed',G[0]));F.add((G[-1],'frontend_norm'));F.add(('frontend_norm','head'))
		for(A,K)in F:
			h=C.get((modality,A,'sequence'));z=C.get((modality,K,'sequence'))
			if h is None or z is None or h.shape[0]!=z.shape[0]:continue
			n=crossfit_transmission(h,z,folds=args.folds,ridge=args.ridge,gamma=args.gamma,modes=args.modes,permutations=args.permutations);report['transmission'][f"{modality}:{A}->{K}:sequence"]=n
	for A in('teacher_raw','embed','frontend_norm','head','core','pooled','contrast','contrast_norm'):
		Q=C.get(('image',A,'sequence'));R=C.get(('text',A,'sequence'))
		if Q is not None and R is not None and Q.shape[0]==R.shape[0]:report['transmission'][f"image↔text:{A}:sequence"]=crossfit_transmission(Q,R,folds=args.folds,ridge=args.ridge,gamma=args.gamma,modes=args.modes,permutations=args.permutations)
	print(f"samples={report["samples_used"]} skipped={M} stop={N} unique_pairs={len(H)}")
	for(key,value)in report['layers'].items():
		if key.endswith(':sequence')and value.get('valid'):print(f"{key:46s} Fexc={value["score"]:.4f} varfrac={value["sample_energy_fraction"]:.4f} PR={value.get("participation_ratio"):.2f} rank99={value.get("rank99")}")
	print('-- transmission (sequence) --')
	for(key,value)in report['transmission'].items():
		if key.endswith(':sequence')and value.get('valid'):o=value.get('permuted_score_mean');print(f"{key:48s} Ftr={value["score"]:.4f} perm={o}")
	Path(args.output).write_text(json.dumps(_json(report),ensure_ascii=False,indent=2),encoding='utf-8');print(f"wrote {args.output}")
if __name__=='__main__':main()