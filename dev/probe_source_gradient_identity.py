'C97/C120: source-swap sensitivity of cross-modal reconstruction gradients.\n\nFor text CE, one fixed text query, target set and context encoding is evaluated\nunder own image Z, another image Z and zero attention.  With\n``--objective image_mse``, one fixed all-mask image query and target image is\nevaluated under own/other TEXT source Z and zero ``img_from_txt`` attention.\nSource Z blocks are detached by default; ``--detach-source 0`` retains the\nsource encoder graph.  No optimizer step, EMA/M-bar update or checkpoint write.\n\nMetrics are sensitivity diagnostics, not pairing accuracy, InfoNCE gradients,\nsemantic correctness or a counterfactual training update.\n\nUsage:\n  python dev/probe_source_gradient_identity.py CKPT MANIFEST     --split eval --samples 16 --all-mask-query --output out.json\n';from __future__ import annotations;import argparse,json,math,sys;from pathlib import Path;from unittest import mock;import torch,torch.nn.functional as F;sys.path.insert(0,str(Path(__file__).resolve().parents[1]));from data_prepare.hf_datasets import mixture_iterator;from dev.common.ckpt import build_model,load_blob,text_content_mask;from training.losses import text_reconstruction_loss,block_mask_patches,mask_patches;from model.image_recon import image_reconstruction_mse
def cosine(a:torch.Tensor,b:torch.Tensor)->float|None:
	if a is None or b is None:return None
	A,B=float(a.norm()),float(b.norm())
	if A==.0 or B==.0:return None
	return float(F.cosine_similarity(a,b,dim=0))
def pair_metrics(g_own:torch.Tensor|None,g_other:torch.Tensor|None,g_zero:torch.Tensor|None,eps:float=1e-12)->dict:
	if g_own is None or g_other is None:return{'available':False}
	d=g_own-g_other;D=.5*(g_own+g_other);B=float(g_own.norm());C=float(g_other.norm());A=float(d.norm());E=float(D.norm());out={'available':True,'own_norm':B,'other_norm':C,'swap_diff_norm':A,'common_norm':E,'swap_relative_to_mean_norm':A/max(eps,.5*(B+C)),'swap_over_common':A/max(eps,E),'own_other_cos':cosine(g_own,g_other),'swap_common_cos':cosine(d,D),'swap_energy_fraction_of_two':A*A/max(eps,B*B+C*C),'zero_available':g_zero is not None}
	if g_zero is not None:u=g_own-g_zero;F=float(u.norm());out.update({'zero_norm':float(g_zero.norm()),'general_source_diff_norm':F,'swap_over_general_source':A/max(eps,F),'own_zero_cos':cosine(g_own,g_zero)})
	return out
def direction_metrics(ce_own:torch.Tensor|None,ce_other:torch.Tensor|None,score_own:torch.Tensor|None,score_other:torch.Tensor|None)->dict:
	if any(v is None for v in(ce_own,ce_other,score_own,score_other)):return{'available':False}
	B=ce_own-ce_other;A=score_own-score_other;E=ce_own+score_own;F=ce_other+score_other;C=E-F;D=-B;out={'available':True,'score_own_norm':float(score_own.norm()),'score_other_norm':float(score_other.norm()),'score_diff_norm':float(A.norm()),'ce_diff_score_dot':float(B@A),'minus_ce_diff_direction_score_change':float(D@A),'minus_ce_diff_score_cos':cosine(D,A),'minus_own_ce_update_score_change':float(-ce_own@A),'minus_own_ce_update_score_cos':cosine(-ce_own,A),'minus_other_ce_update_score_change':float(-ce_other@A),'minus_other_ce_update_score_cos':cosine(-ce_other,A),'ce_diff_score_cos':cosine(B,A),'normalizer_diff_norm':float(C.norm()),'minus_normalizer_diff_direction_score_change':float(-C@A),'minus_normalizer_diff_score_cos':cosine(-C,A),'score_diff_squared_norm':float(A@A),'identity_minus_dce_dot_ds':float(-B@A),'identity_normalizer_plus_score':float(-C@A+A@A)};return out
def flatten_group_gradients(rows,grads,pindex,name:str)->torch.Tensor|None:
	A=[]
	for(B,p)in rows:
		g=grads[name][pindex[id(p)]]
		if g is None:g=torch.zeros_like(p)
		A.append(g.detach().float().reshape(-1).cpu())
	return torch.cat(A)if A else None
def accumulate_vectors(accum:dict,vectors:dict)->dict:
	for(name,value)in vectors.items():
		if value is None:continue
		if accum.get(name)is None:accum[name]=value.clone()
		else:accum[name].add_(value)
	return accum
def averaged_vectors(accum:dict,count:int)->dict:
	if count<1:raise ValueError('window count must be positive')
	return{name:accum.get(name)/float(count)if accum.get(name)is not None else None for name in('own','other','zero')}
def difference_retention(sum_own:torch.Tensor|None,sum_other:torch.Tensor|None,sample_diff_norms:list[float],eps:float=1e-12)->float|None:
	A=float(sum(sample_diff_norms))
	if sum_own is None or sum_other is None or A<=eps:return None
	B=float((sum_own-sum_other).norm());return B/max(eps,A)
def parameter_groups(model)->dict[str,list]:
	F=[(n,p)for(n,p)in model.named_parameters()if p.requires_grad];B,D=[],set()
	for(n,p)in F:
		if id(p)not in D:D.add(id(p));B.append((n,p))
	def A(prefixes):return[(n,p)for(n,p)in B if n.startswith(prefixes)]
	C={'all_trainable':B,'txt_from_img_reader':A(('txt_from_img.',)),'img_from_txt_reader':A(('img_from_txt.',)),'image_decoder':A(('image_decoder.',)),'text_decoder':A(('text_decoder.',)),'text_online_head':A(('text_online.head.',)),'text_online_core':A(('text_online.core.','text_online.trunk.')),'shared_online':A(('shared_online.',)),'image_online_head':A(('image_online.head.',)),'image_online_core':A(('image_online.core.','image_online.trunk.'))};E=set()
	for(G,rows)in C.items():
		if G not in('all_trainable','other_trainable'):E.update(n for(n,A)in rows)
	H=[(n,p)for(n,p)in B if n not in E];C['other_trainable']=H;return C
def _paired_stats(records, own_key, other_key, *, bootstrap_draws=2000, seed=20261212, predicate=None):
	"""Paired per-sample difference summary; positive delta means other is worse."""
	import random
	rows=[r for r in records if r.get(own_key) is not None and r.get(other_key) is not None and (predicate is None or predicate(r))]
	if not rows:return {'n':0}
	deltas=[float(r[other_key])-float(r[own_key]) for r in rows]
	mean=sum(deltas)/len(deltas);ordered=sorted(deltas)
	def quantile(q):
		pos=q*(len(ordered)-1);lo=int(pos);hi=min(lo+1,len(ordered)-1)
		return ordered[lo]+(ordered[hi]-ordered[lo])*(pos-lo)
	rng=random.Random(seed)
	if bootstrap_draws>0 and len(deltas)>1:
		means=[]
		for _ in range(bootstrap_draws):
			sample=[deltas[rng.randrange(len(deltas))] for _ in deltas]
			means.append(sum(sample)/len(sample))
		means.sort();ci=[means[int(.025*(len(means)-1))],means[int(.975*(len(means)-1))]]
	else:ci=None
	own=[float(r[own_key]) for r in rows];other=[float(r[other_key]) for r in rows]
	return {'n':len(rows),'own_mean':sum(own)/len(own),'other_mean':sum(other)/len(other),'mean_delta_other_minus_own':mean,'median_delta_other_minus_own':quantile(.5),'mean_relative_delta_vs_own':mean/max(1e-12,sum(own)/len(own)),'worse_count':sum(d>0 for d in deltas),'improved_count':sum(d<0 for d in deltas),'unchanged_count':sum(d==0 for d in deltas),'worse_fraction':sum(d>0 for d in deltas)/len(deltas),'delta_q05':quantile(.05),'delta_q95':quantile(.95),'bootstrap_mean_ci95':ci,'bootstrap_draws':bootstrap_draws if ci else 0,'boundary':'paired eval-window samples, not independent replication or population evidence'}


def _mean_key(records,key):
	values=[float(r[key]) for r in records if r.get(key) is not None]
	return sum(values)/len(values) if values else None


def _masked_pool(z,valid):
	w=valid.to(z.dtype).unsqueeze(-1)
	return (z*w).sum(dim=1)/w.sum(dim=1).clamp_min(1.0)


def run_forward_only(args,blob,cfg,tok,model,device):
	"""Read-only B=1 source swap panel for image reconstruction MSE."""
	pad_id=tok.pad_id;manifest=json.loads(Path(args.manifest).read_text())
	if not manifest.get(args.split):raise SystemExit(f"manifest has no {args.split} specs")
	if args.decoder_fp32:model.image_decoder.float()
	iterator=mixture_iterator(manifest[args.split],tok,pad_id,cfg.text_len,cfg.image_size,seed=args.seed,shuffle_buffer=args.shuffle_buffer,include_source=True,augment=False)
	for _ in range(args.skip):next(iterator)
	dtype=next(model.image_online.parameters()).dtype;records=[]
	import hashlib
	def image_sha(image_tensor):
		return hashlib.sha256(image_tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
	from collections import deque
	baseline_targets=[]
	future=deque()
	def next_row():
		image,ids,source=next(iterator)
		return image,ids,source,image_sha(image)
	for _ in range(args.samples+args.donor_gap):future.append(next_row())
	for index in range(args.samples):
		image,ids,source,current_sha=future.popleft()
		donor_index=min(args.donor_gap,len(future)-1)
		other_image,other_ids,other_source,other_sha=future[donor_index]
		future.append(next_row())
		if torch.as_tensor(ids).ndim!=1 or torch.as_tensor(other_ids).ndim!=1:raise RuntimeError('expected 1D text ids')
		image=image.unsqueeze(0).to(device=device,dtype=dtype)
		if args.constant_baselines:
			from model.image_recon import normalize_image_target
			baseline_targets.append(normalize_image_target(cfg,image.float()).cpu())
		ids=torch.as_tensor(ids).unsqueeze(0).to(device)
		other_ids=torch.as_tensor(other_ids).unsqueeze(0).to(device)
		del other_image
		with torch.no_grad():
			query_mask=torch.ones(1,cfg.n_patches,dtype=torch.bool,device=device)
			query,query_valid=model.image_online(image,mask=query_mask)
			def encode(text_ids):
				z,valid=model.text_online(text_ids,pad_id=pad_id)
				return z.detach(),valid
			own_z,own_valid=encode(ids);other_z,other_valid=encode(other_ids);repeat_z,repeat_valid=encode(ids)
			hard=None;hard_z=None;hard_valid=None;hard_cos=None;hard_offset=None;hard_excluded=0
			if args.hard_bank_size>0:
				clean_z,clean_valid=model.image_online(image)
				image_key=_masked_pool(clean_z.float(),clean_valid)
				candidate_rows=list(future)[:args.hard_bank_size]
				candidate_z=[];candidate_valid=[];candidate_keys=[];candidate_offsets=[]
				for offset,(_,cand_ids,_,cand_sha) in enumerate(candidate_rows,start=1):
					if cand_sha==current_sha:
						hard_excluded+=1;continue
					cand_ids_t=torch.as_tensor(cand_ids).unsqueeze(0).to(device)
					cz,cv=encode(cand_ids_t)
					candidate_z.append(cz);candidate_valid.append(cv)
					candidate_keys.append(_masked_pool(cz.float(),cv))
					candidate_offsets.append(offset)
				if candidate_keys:
					qk=F.normalize(image_key,dim=-1,eps=1e-8)
					ck=F.normalize(torch.cat(candidate_keys,dim=0),dim=-1,eps=1e-8)
					sims=(qk@ck.t()).reshape(-1)
					selected=int(sims.argmax().item())
					hard_z=candidate_z[selected];hard_valid=candidate_valid[selected]
					hard_cos=float(sims[selected].item());hard_offset=candidate_offsets[selected]
			def evaluate(source_z,source_valid,*,zero_attention=False):
				if zero_attention:
					with mock.patch.object(model.img_from_txt,'_attend',return_value=source_z.new_zeros(1,query.size(1),cfg.dim)):
						reader_z=model.img_from_txt(query,source_z,q_valid=query_valid,source_valid=source_valid)
				else:
					reader_z=model.img_from_txt(query,source_z,q_valid=query_valid,source_valid=source_valid)
				decoder_input=reader_z.float() if args.decoder_fp32 else reader_z
				pred=model.image_decoder(decoder_input,valid=query_valid)
				mse=image_reconstruction_mse(cfg,pred.float(),image.float())
				return {'mse':mse,'reader':reader_z.float(),'pred':pred.float()}
			own=evaluate(own_z,own_valid);other=evaluate(other_z,other_valid)
			hard_eval=evaluate(hard_z,hard_valid) if hard_z is not None else None
			zero=evaluate(own_z,own_valid,zero_attention=True);repeat=evaluate(repeat_z,repeat_valid)
			def response(base,changed):
				diff=changed-base
				return {'absdiff':float(diff.abs().mean()),'rel_rms':float(diff.square().mean().sqrt()/base.square().mean().sqrt().clamp_min(1e-12))}
			ro=response(own['reader'],other['reader']);rz=response(own['reader'],zero['reader']);rr=response(own['reader'],repeat['reader'])
			po=response(own['pred'],other['pred']);pz=response(own['pred'],zero['pred']);pr=response(own['pred'],repeat['pred'])
			rh=response(own['reader'],hard_eval['reader']) if hard_eval is not None else None
			ph=response(own['pred'],hard_eval['pred']) if hard_eval is not None else None
			own_pool=_masked_pool(own_z.float(),own_valid);other_pool=_masked_pool(other_z.float(),other_valid)
			source_cos=float(F.cosine_similarity(own_pool,other_pool,dim=-1).mean())
			row={'index':index,'source':source,'other_source':other_source,'current_image_sha256':current_sha,'other_image_sha256':other_sha,'same_transformed_image':current_sha==other_sha,'donor_row_offset':donor_index+1,'n_text_valid':int(own_valid.sum()),'other_text_valid':int(other_valid.sum()),'image_query':'all_mask','own_mse':float(own['mse']),'other_mse':float(other['mse']),'zero_attention_mse':float(zero['mse']),'repeat_mse':float(repeat['mse']),'delta_other_minus_own':float(other['mse']-own['mse']),'hard_mse':float(hard_eval['mse']) if hard_eval is not None else None,'delta_hard_minus_own':float(hard_eval['mse']-own['mse']) if hard_eval is not None else None,'hard_key_cos':hard_cos,'hard_row_offset':hard_offset,'hard_same_image_excluded':hard_excluded,'hard_reader_relrms_vs_own':rh['rel_rms'] if rh else None,'hard_pred_relrms_vs_own':ph['rel_rms'] if ph else None,'own_text_ids':ids.detach().cpu().tolist(),'other_text_ids':other_ids.detach().cpu().tolist(),'delta_zero_minus_own':float(zero['mse']-own['mse']),'delta_repeat_minus_own':float(repeat['mse']-own['mse']),'reader_z_absdiff_other_vs_own':ro['absdiff'],'reader_z_relrms_other_vs_own':ro['rel_rms'],'reader_z_absdiff_zero_vs_own':rz['absdiff'],'reader_z_relrms_zero_vs_own':rz['rel_rms'],'reader_z_absdiff_repeat_vs_own':rr['absdiff'],'pred_absdiff_other_vs_own':po['absdiff'],'pred_relrms_other_vs_own':po['rel_rms'],'pred_absdiff_zero_vs_own':pz['absdiff'],'pred_relrms_zero_vs_own':pz['rel_rms'],'pred_absdiff_repeat_vs_own':pr['absdiff'],'source_pooled_cos_other_own':source_cos}
			records.append(row)
			print(json.dumps({'index':index,'own':row['own_mse'],'other_minus_own':row['delta_other_minus_own'],'zero_minus_own':row['delta_zero_minus_own'],'reader_relrms_other':ro['rel_rms'],'pred_relrms_other':po['rel_rms']}),flush=True)
	summary={'other_minus_own':_paired_stats(records,'own_mse','other_mse',bootstrap_draws=args.bootstrap_draws),'cross_image_other_minus_own':_paired_stats(records,'own_mse','other_mse',bootstrap_draws=args.bootstrap_draws,predicate=lambda r:not r.get('same_transformed_image',False)),'hard_selected_minus_own':_paired_stats(records,'own_mse','hard_mse',bootstrap_draws=args.bootstrap_draws),'same_image_other_minus_own':_paired_stats(records,'own_mse','other_mse',bootstrap_draws=args.bootstrap_draws,predicate=lambda r:r.get('same_transformed_image',False)),'zero_minus_own':_paired_stats(records,'own_mse','zero_attention_mse',bootstrap_draws=args.bootstrap_draws),'repeat_minus_own':_paired_stats(records,'own_mse','repeat_mse',bootstrap_draws=args.bootstrap_draws),'same_image_donor_count':sum(bool(r.get('same_transformed_image')) for r in records),'mean_reader_relrms_other_vs_own':_mean_key(records,'reader_z_relrms_other_vs_own'),'mean_reader_relrms_zero_vs_own':_mean_key(records,'reader_z_relrms_zero_vs_own'),'mean_reader_absdiff_repeat_vs_own':_mean_key(records,'reader_z_absdiff_repeat_vs_own'),'mean_pred_relrms_other_vs_own':_mean_key(records,'pred_relrms_other_vs_own'),'mean_pred_relrms_zero_vs_own':_mean_key(records,'pred_relrms_zero_vs_own'),'mean_pred_absdiff_repeat_vs_own':_mean_key(records,'pred_absdiff_repeat_vs_own'),'mean_source_pooled_cos_other_own':_mean_key(records,'source_pooled_cos_other_own')}
	baselines=None
	if args.constant_baselines:
		targets=torch.cat(baseline_targets,dim=0).float()
		scalar=targets.mean()
		pixel_mean=targets.mean(dim=0,keepdim=True)
		baselines={
			'n_images':int(targets.shape[0]),
			'zero_prediction_mse':float(targets.square().mean()),
			'global_scalar_mean':float(scalar),
			'global_scalar_mean_mse':float((targets-scalar).square().mean()),
			'batch_pixelwise_oracle_mean_mse':float((targets-pixel_mean).square().mean()),
			'batch_pixelwise_oracle_boundary':'mean over the same evaluation targets; descriptive oracle, not training-set mean or generalization baseline',
			'per_image_mean_predictor_mse':float((targets-targets.mean(dim=(1,2,3),keepdim=True)).square().mean()),
			'own_model_mse_mean':sum(r['own_mse'] for r in records)/max(len(records),1),
		}
	payload={'schema':'c202_image_source_forward_sensitivity_v3','ckpt':args.ckpt,'step':blob.get('step'),'manifest':args.manifest,'split':args.split,'seed':args.seed,'skip':args.skip,'shuffle_buffer':args.shuffle_buffer,'constant_baselines':baselines,'donor_gap':args.donor_gap,'samples_requested':args.samples,'samples_used':len(records),'objective':'image_mse','image_query':'all_mask','image_recon_reduction':getattr(cfg,'image_recon_reduction','pixel_mean'),'rgb_normalization':getattr(cfg,'rgb_normalization','none'),'decoder_fp32':bool(args.decoder_fp32),'mse_score_fp32':True,'source_protocol':f'own=paired caption; other=caption {args.donor_gap} rows ahead in the deterministic stream (not audited negative); same_transformed_image compares SHA-256 of the normalized legal RGB tensor; zero_attention=mock img_from_txt._attend output to zeros, query residual/MLP retained; repeat=re-encode identical caption; same image query/target/decoder within each row','summary':summary,'records':records,'boundary':'source sensitivity only: own/other/zero differences show use of a general or swapped text source, not correct pairing, semantic negative validity, alignment, or training benefit. Two skip windows are different data windows, not independent replications.'}
	Path(args.output).write_text(json.dumps(payload,indent=2),encoding='utf-8')
	print(json.dumps({'output':args.output,'samples':len(records),'summary':summary},indent=2),flush=True)
	return 0


def main(argv=None)->int:
	A=argparse.ArgumentParser(description=__doc__);A.add_argument('ckpt');A.add_argument('manifest');A.add_argument('--split',choices=['eval','train'],default='eval');A.add_argument('--samples',type=int,default=16);A.add_argument('--skip',type=int,default=0);A.add_argument('--seed',type=int,default=123);A.add_argument('--shuffle-buffer',type=int,default=0,help='forward-only stream shuffle buffer; historical default 0');A.add_argument('--constant-baselines',action='store_true',help='forward-only: compute zero/scalar/current-eval pixel-mean MSE references');A.add_argument('--mask-seed',type=int,default=9700);A.add_argument('--all-mask-query',action='store_true');A.add_argument('--decoder-valid',action='store_true',help='pass target valid to decoder; default historical no-valid path');A.add_argument('--detach-source',type=int,default=1,help='1=no source-encoder gradient (default); 0 retains source graph');A.add_argument('--source-kind',choices=['image','text_oracle'],default='image',help='text_oracle uses clean text Z including answers; diagnostic upper bound only');A.add_argument('--objective',choices=('text_ce','image_mse'),default='text_ce',help='text CE (original C97) or image reconstruction MSE (C119)');A.add_argument('--image-query',choices=('all_mask','random_mask'),default='all_mask');A.add_argument('--image-mask-ratio',type=float,default=.5);A.add_argument('--window',type=int,default=1,help='number of valid B=1 microbatches per accumulated diagnostic window');A.add_argument('--forward-only',action='store_true',help='image_mse: no parameter gradients; run own/other/zero/repeat source sensitivity panel');A.add_argument('--decoder-fp32',action='store_true',help='forward-only: cast image_decoder to fp32 and score MSE in fp32');A.add_argument('--bootstrap-draws',type=int,default=2000,help='forward-only paired-mean bootstrap draws; 0 disables');A.add_argument('--donor-gap',type=int,default=1,help='forward-only: use the caption this many deterministic rows ahead as other source');A.add_argument('--hard-bank-size',type=int,default=0,help='forward-only: also select max-cos text source among next N rows, excluding same-image rows; 0 disables');A.add_argument('--output',required=True);args=A.parse_args(argv)
	if args.forward_only and args.objective!='image_mse':raise SystemExit('--forward-only currently requires --objective image_mse')
	if not args.forward_only and not torch.cuda.is_available():raise SystemExit('this 0.3B gradient probe requires CUDA')
	if args.samples<1:raise SystemExit('samples must be positive')
	if args.donor_gap<1:raise SystemExit('donor_gap must be >=1')
	if args.hard_bank_size<0:raise SystemExit('hard_bank_size must be >=0')
	if args.window<1:raise SystemExit('window must be positive')
	if args.samples%args.window:raise SystemExit('samples must be divisible by window for complete windows')
	device=torch.device('cuda');blob=load_blob(args.ckpt)
	if args.forward_only:
		cfg,tok,model=build_model(blob,torch.device('cpu'),eval_mode=True)
		for attr in ('image_target','text_target','shared_target','anchor_image','anchor_text'):
			if getattr(model,attr,None) is not None:delattr(model,attr)
		model.to(device=device,dtype=torch.bfloat16).eval()
	else:
		cfg,tok,model=build_model(blob,device,eval_mode=False);model.to(dtype=torch.bfloat16).eval()
	pad_id,m=tok.pad_id,tok.mask_id;manifest=json.loads(Path(args.manifest).read_text())
	if not manifest.get(args.split):raise SystemExit(f"manifest has no {args.split} specs")
	Z=mixture_iterator(manifest[args.split],tok,pad_id,cfg.text_len,cfg.image_size,seed=args.seed,shuffle_buffer=0,include_source=True,augment=False)
	for y in range(args.skip):next(Z)
	C=parameter_groups(model);a=[p for(A,p)in C['all_trainable']];pindex={id(p):i for(i,p)in enumerate(a)};b=[];J=[];K={A:{}for A in C};c={A:{}for A in C};S={A:[]for A in C};E=[];n=next(model.image_online.parameters()).dtype
	if args.forward_only:
		if args.window!=1:raise SystemExit('--forward-only requires --window 1')
		return run_forward_only(args,blob,cfg,tok,model,device)
	for L in range(args.samples):
		torch.manual_seed(args.mask_seed+L);torch.cuda.manual_seed_all(args.mask_seed+L);M,ids,s=next(Z);d,N,t=next(Z)
		if torch.as_tensor(ids).ndim!=1 or torch.as_tensor(N).ndim!=1:raise RuntimeError('unexpected text sample contract; expected 1D token id lists')
		M=M.unsqueeze(0).to(device=device,dtype=n);d=d.unsqueeze(0).to(device=device,dtype=n);ids=torch.as_tensor(ids).unsqueeze(0).to(device);N=torch.as_tensor(N).unsqueeze(0).to(device);valid=ids!=pad_id;e=text_content_mask(ids,tok,pad_id);u=e.to(torch.long).cumsum(1)-1;T=e&(u[0]%2==1)&(e.sum()>=4)
		if args.objective=='text_ce'and int(T.sum())==0:continue
		f=ids.clone();f[T]=m
		if args.all_mask_query:f[valid]=m
		U=None;V=None;O=None
		if args.objective=='image_mse':
			if args.image_query=='all_mask':O=torch.ones(1,cfg.n_patches,dtype=torch.bool,device=device)
			else:O=mask_patches(1,cfg.n_patches,args.image_mask_ratio,device)
			U,V=model.image_online(M,mask=O)
		g=model.text_online(f,pad_id=pad_id)[0]if args.objective=='text_ce'else None
		def W(image,text_ids=None):
			if args.objective=='image_mse':
				if args.detach_source:
					with torch.no_grad():z,v=model.text_online(text_ids,pad_id=pad_id)
					return z.detach(),v
				return model.text_online(text_ids,pad_id=pad_id)
			if args.detach_source:
				with torch.no_grad():z,v=model.image_online(image)
				return z.detach(),v
			z,v=model.image_online(image);return z,v
		if args.objective=='image_mse':G,X=W(None,ids);H,h=W(None,N)
		elif args.source_kind=='text_oracle':
			with torch.no_grad():G,X=model.text_online(ids,pad_id=pad_id);H,h=model.text_online(N,pad_id=pad_id)
			G,H=G.detach(),H.detach()
		else:G,X=W(M);H,h=W(d)
		def i(source_z,source_valid,zero=False):
			if args.objective=='image_mse':
				E=U.size(1)
				if zero:
					with mock.patch.object(model.img_from_txt,'_attend',return_value=source_z.new_zeros(1,E,cfg.dim)):A=model.img_from_txt(U,source_z,q_valid=V,source_valid=source_valid)
				else:A=model.img_from_txt(U,source_z,q_valid=V,source_valid=source_valid)
				pred=model.image_decoder(A,valid=V);B=image_reconstruction_mse(cfg,pred,M);return B,None
			if zero:
				with mock.patch.object(model.txt_from_img,'_attend',return_value=source_z.new_zeros(1,valid.size(1),cfg.dim)):A=model.txt_from_img(g,source_z,q_valid=valid,source_valid=source_valid)
			else:A=model.txt_from_img(g,source_z,q_valid=valid,source_valid=source_valid)
			H,logits,C=text_reconstruction_loss(model.text_decoder,A,ids,pad_id,source_is_text=False,valid=valid if args.decoder_valid else None,loss_valid=T);D=logits.float();B=F.cross_entropy(D,ids[C]);G=D.gather(1,ids[C].unsqueeze(1)).mean();return B,G
		o={'own':i(G,X),'other':i(H,h),'zero':i(G,X,zero=True)};D={k:v[0]for(k,v)in o.items()};P={k:v[1]for(k,v)in o.items()};grads={};j={}
		for(name,v)in D.items():
			w=torch.autograd.grad(v,a,retain_graph=True,allow_unused=True);grads[name]=w
			if args.objective=='text_ce':j[name]=torch.autograd.grad(P[name],a,retain_graph=True,allow_unused=True)
		I={};p={}
		for(B,rows)in C.items():
			vectors={name:flatten_group_gradients(rows,grads,pindex,name)for name in('own','other','zero')};k={name:flatten_group_gradients(rows,j,pindex,name)for name in('own','other')}if args.objective=='text_ce'else{};p[B]=vectors;I[B]=pair_metrics(vectors['own'],vectors['other'],vectors['zero'])
			if args.objective=='text_ce':I[B]['target_score_direction']=direction_metrics(vectors['own'],vectors['other'],k['own'],k['other'])
			accumulate_vectors(K[B],vectors);accumulate_vectors(c[B],k)
			if I[B].get('available'):S[B].append(I[B]['swap_diff_norm'])
		E.append(L);q={'index':L,'source':s,'other_source':t,'n_text_valid':int(valid.sum()),'n_ce':int(T.sum())if args.objective=='text_ce'else None,'objective':args.objective,'image_query':args.image_query if args.objective=='image_mse'else None,'image_mask_changed':int(O.sum().detach().cpu())if O is not None else None,'losses':{k:float(v.detach())for(k,v)in D.items()},'ce':{k:float(v.detach())for(k,v)in D.items()}if args.objective=='text_ce'else None,'mse':{k:float(v.detach())for(k,v)in D.items()}if args.objective=='image_mse'else None,'target_score':{k:float(v.detach())for(k,v)in P.items()}if args.objective=='text_ce'else None,'target_score_other_minus_own':float(P['other'].detach()-P['own'].detach())if args.objective=='text_ce'else None,'delta_other_minus_own':float(D['other'].detach()-D['own'].detach()),'delta_zero_minus_own':float(D['zero'].detach()-D['own'].detach()),'groups':I};b.append(q);l=I['all_trainable'];print(json.dumps({'index':L,'losses':q['losses'],'swap_relative':l.get('swap_relative_to_mean_norm'),'swap_over_general':l.get('swap_over_general_source'),'own_other_cos':l.get('own_other_cos')}),flush=True);del grads,j,D,P,g,G,H,p
		if len(E)==args.window:
			count=len(E);Y={}
			for B in C:
				Q=averaged_vectors(K[B],count);R=pair_metrics(Q['own'],Q['other'],Q['zero']);R['difference_retention']=difference_retention(K[B].get('own'),K[B].get('other'),S[B]);R['sample_diff_norm_sum']=float(sum(S[B]))
				if args.objective=='text_ce':r=averaged_vectors(c[B],count);R['target_score_direction']=direction_metrics(Q['own'],Q['other'],r['own'],r['other'])
				R['microbatch_count']=count;Y[B]=R
			J.append({'window':len(J),'indices':list(E),'microbatch_count':count,'gradient_scale':1./count,'groups':Y});print(json.dumps({'window':len(J)-1,'indices':list(E),'swap_relative':Y['all_trainable'].get('swap_relative_to_mean_norm'),'difference_retention':Y['all_trainable'].get('difference_retention')}),flush=True);K={A:{}for A in C};c={A:{}for A in C};S={A:[]for A in C};E=[]
	x={'schema':'c98_accumulated_source_gradient_v1','ckpt':args.ckpt,'step':blob.get('step'),'split':args.split,'seed':args.seed,'skip':args.skip,'mask_seed':args.mask_seed,'all_mask_query':args.all_mask_query,'objective':args.objective,'image_query':args.image_query,'image_mask_ratio':args.image_mask_ratio,'image_recon_reduction':getattr(cfg,'image_recon_reduction','pixel_mean'),'rgb_normalization':getattr(cfg,'rgb_normalization','none'),'decoder_valid':args.decoder_valid,'detach_source':bool(args.detach_source),'source_kind':args.source_kind,'samples_requested':args.samples,'samples_used':len(b),'window':args.window,'window_semantics':'windows close after exactly window valid B=1 samples; each scalar is microbatch mean CE, and vectors use the same 1/window linear scaling as micro_loss/window.backward(); separate autograd.grad outputs are cast to fp32 CPU before summation, so this is not a bitwise reproduction of bf16 parameter-grad accumulation or the full training loss; no optimizer step','completed_windows':len(J),'incomplete_window_indices':list(E),'weight_semantics':'unweighted fp32 CE gradient; PAC/cross weights multiply norms but cancel ratios','boundary':'source-swap sensitivity is not pairing accuracy or semantic identity; other is the next sequential sample and is not an audited hard negative; accumulation is not Adam update or M-bar statistics','records':b,'windows':J};Path(args.output).write_text(json.dumps(x,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())