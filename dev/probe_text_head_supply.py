'Read-only text-head scale, low-energy geometry and preclip loss gradients.\n\nOne simulated optimizer window consists of ``--samples`` B=1 microbatches\n(normally 4).  ``raw._reset_ac_buffer()`` is called once at the beginning;\nthere is no optimizer step, backward accumulation, EMA commit, checkpoint\nwrite or clipping.  Every actual nonzero entry of ``weighted`` and ``total``\nis differentiated separately with respect to ``text_online.head.weight``.\n\nLow-energy subspaces are *smallest reliable eigenvectors of centered sample\ncovariance* of clean text-head input H and pre-core output Z=W H+b.  Token rows\nare all non-pad positions; sequence rows are masked token means, one per\nsequence.  They are not claims about information recovery, null spaces,\nparameter reachability, Adam updates or causality.\n\nUsage:\n  JEPA_REPO=/path/to/repo python dev/probe_text_head_supply.py CKPT MANIFEST       --output out.json --samples 4 --seed 123 --step 100 --total-steps 100\n\nSet JEPA_REPO when this file is staged outside the repository.  The optional\n``--set KEY=VALUE`` changes the in-memory cfg only (including construction);\nit never writes the checkpoint or production code.\n';from __future__ import annotations;import argparse,gc,json,math,os,sys;from pathlib import Path;import torch;_REPO_ROOT=Path(os.environ.get('JEPA_REPO',str(Path(__file__).resolve().parents[1]))).expanduser()
if(_REPO_ROOT/'dev'/'common'/'ckpt.py').is_file():sys.path.insert(0,str(_REPO_ROOT))
else:sys.path.insert(0,os.getcwd())
from data_prepare.hf_datasets import mixture_iterator;from dev.common.ckpt import build_model,load_blob,step_of;from model.config import MJEPAConfig,config_from_checkpoint;from training.losses import maybe_autocast;SCHEMA='text_head_supply_audit_v1';LOW_Q=16
def _finite(value):
	if value is None:return None
	value=float(value);return value if math.isfinite(value)else None
def _basic_tensor_stats(t:torch.Tensor)->dict:x=t.detach().float();return{'shape':list(x.shape),'numel':int(x.numel()),'frobenius':_finite(x.norm()),'rms':_finite(x.square().mean().sqrt()),'mean':_finite(x.mean()),'min':_finite(x.min()),'max':_finite(x.max()),'all_finite':bool(torch.isfinite(x).all())}
def _weight_stats(head)->dict:
	kind=type(head).__name__;out={'kind':kind,'weight_gradient_available':False};weight=getattr(head,'weight',None)
	if weight is None:
		out['note']='Identity or weightless head; W and W gradients are not defined.'
		if isinstance(head,torch.nn.Identity):out['identity']=True
		return out
	if weight.ndim!=2:out['note']=f"expected a 2D head matrix, got shape {tuple(weight.shape)}";return out
	w=weight.detach().float();d_out,d_in=w.shape;s=torch.linalg.svdvals(w);s2=s.square();sum_s=float(s.sum());sum_s2=float(s2.sum());sum_s4=float(s2.square().sum());row_norm=w.norm(dim=1);out.update(_basic_tensor_stats(w));out.update({'d_out':int(d_out),'hidden_in':int(d_in),'rank_cap':int(min(d_out,d_in)),'sv_max':_finite(s[0]),'sv_min':_finite(s[-1]),'sv_median':_finite(s.median()),'stable_rank_fro2_over_smax2':_finite(sum_s2/max(float(s2[0]),1e-30)),'effective_rank_s2_pr':_finite(sum_s2*sum_s2/max(sum_s4,1e-30)),'effective_rank_s_pr':_finite(sum_s*sum_s/max(sum_s2,1e-30)),'row_norm_mean':_finite(row_norm.mean()),'row_norm_std':_finite(row_norm.std(unbiased=False)),'row_norm_min':_finite(row_norm.min()),'row_norm_median':_finite(row_norm.median()),'row_norm_max':_finite(row_norm.max()),'effective_rank_definition':'r_s2=(sum_i s_i^2)^2/sum_i s_i^4; r_s=(sum_i s_i)^2/sum_i s_i^2; stable_rank=||W||_F^2/s_max^2'});bias=getattr(head,'bias',None);out['bias']=None if bias is None else _basic_tensor_stats(bias);out['weight_gradient_available']=bool(weight.requires_grad);return out
def _frontend_norm_stats(encoder)->dict:
	norm=getattr(getattr(encoder,'frontend',None),'norm',None)
	if norm is None:return{'present':False}
	out={'present':True,'kind':type(norm).__name__}
	for name in('weight','bias'):tensor=getattr(norm,name,None);out[name]=None if tensor is None else _basic_tensor_stats(tensor)
	return out
def _rows_from_tokens(t:torch.Tensor,valid:torch.Tensor)->dict[str,torch.Tensor]:
	'Return token rows and one masked mean row per nonempty sequence.'
	if t.ndim!=3 or t.shape[0]<1:raise ValueError(f"expected [B,L,p] clean head tensor, got {tuple(t.shape)}")
	v=valid.to(device=t.device,dtype=torch.bool)
	if v.shape!=t.shape[:2]:raise ValueError(f"valid shape {tuple(v.shape)} does not match {tuple(t.shape[:2])}")
	token_rows=t[v];counts=v.sum(dim=1).clamp_min(1).to(t.dtype);sequence_means=(t*v.unsqueeze(-1).to(t.dtype)).sum(dim=1)/counts.unsqueeze(-1);nonempty=v.any(dim=1);sequence_rows=sequence_means[nonempty];return{'token':token_rows,'sequence':sequence_rows}
def _covariance_space(rows:torch.Tensor,q:int=LOW_Q)->dict:
	'Scale summaries and smallest reliable nonzero covariance directions.\n\n    The Gram matrix Xc Xc^T is diagonalized because n << p for hidden=1024.\n    Its eigenvectors are mapped back to feature space.  For n<2 there are no\n    centered directions and q_eff=0 rather than fabricated coordinate axes.\n    ';x=rows.detach().float();n,p=x.shape;q_req=min(int(q),max(p-1,0));result={'n':int(n),'dim':int(p),'q_requested':int(q_req),'rank_cap_n_minus_1':int(max(n-1,0)),'rms':_finite(x.square().mean().sqrt())if x.numel()else None,'mean_vector_norm':_finite(x.mean(dim=0).norm())if n else None,'row_rms_mean':_finite(x.square().mean(dim=1).sqrt().mean())if n else None,'q_definition':'min(16, p-1); selected from reliable positive eigenvalues in ascending order'}
	if n==0:result.update({'available':False,'reason':'NO_ROWS','q_eff':0});return{'summary':result,'basis':None}
	mean=x.mean(dim=0);xc=x-mean;marginal_var=xc.square().sum(dim=0)/float(max(n,1));var_total=float(marginal_var.sum());q_marg=min(q_req,p)
	if q_marg>0:bottom_var=torch.topk(marginal_var,k=q_marg,largest=False).values;bottom_energy=float(bottom_var.sum())
	else:bottom_energy=.0
	result.update({'variance_median_per_dim':_finite(marginal_var.median()),'variance_mean_per_dim':_finite(marginal_var.mean()),'centered_trace_population':_finite(var_total),'bottom_q_marginal_variance_energy':_finite(bottom_energy),'bottom_q_marginal_variance_energy_fraction':_finite(bottom_energy/var_total)if var_total>1e-30 else None,'marginal_low_q':int(q_marg),'low_variance_dimension_definition':'q smallest centered marginal variances (population denominator n); this is coordinate-wise variance, not covariance-subspace energy'})
	if n<2:result.update({'available':False,'reason':'N_LT_2_CENTERED_COVARIANCE_RANK_ZERO','q_eff':0,'lambda_max':None,'eigenvalue_reliability_tol':None});return{'summary':result,'basis':None}
	gram=xc@xc.t();gram=.5*(gram+gram.t());gram_evals,gram_evecs=torch.linalg.eigh(gram);scale=float(gram_evals[-1].clamp_min(.0));eps=torch.finfo(torch.float32).eps;tol=max(eps*max(n,p)*scale,1e-12*scale);reliable=torch.nonzero(gram_evals>tol,as_tuple=False).flatten();selected=reliable[:q_req]if q_req else reliable[:0];lambdas=gram_evals.clamp_min(.0)/float(n-1);lambda_max=float(lambdas[-1]);total_lambda=float(lambdas.sum());sel_lambdas=lambdas[selected]if selected.numel()else lambdas[:0];result.update({'available':bool(selected.numel()),'reason':'OK'if selected.numel()else'NO_RELIABLE_POSITIVE_EIGENVALUE','q_eff':int(selected.numel()),'reliable_positive_count':int(reliable.numel()),'lambda_max':_finite(lambda_max),'eigenvalue_reliability_tol_gram':_finite(tol),'eigenvalue_reliability_tol_covariance':_finite(tol/float(n-1)),'eigenvalue_tol_definition':'Gram eigenvalue > max(eps_fp32*max(n,p)*lambda_max_gram, 1e-12*lambda_max_gram); covariance eigenvalues use denominator n-1','selected_covariance_eigenvalues':[_finite(v)for v in sel_lambdas.tolist()],'selected_subspace_energy_fraction':_finite(float(sel_lambdas.sum())/total_lambda)if total_lambda>1e-30 else None,'smallest_covariance_eigenvalues_ascending':[_finite(v)for v in lambdas[:min(n,q_req+4)].tolist()],'covariance_rank_cap':int(min(n-1,p))})
	if selected.numel()==0:return{'summary':result,'basis':None}
	a=gram_evecs[:,selected];mu=gram_evals[selected].clamp_min(tol);basis=xc.t()@a/mu.sqrt().unsqueeze(0);basis=torch.nn.functional.normalize(basis,dim=0,eps=1e-12);return{'summary':result,'basis':basis.detach()}
def _projection_energy(g:torch.Tensor|None,space:dict,side:str)->dict:
	if g is None:return{'available':False,'reason':'GRADIENT_NONE'}
	basis=space.get('basis');q=int(space['summary'].get('q_eff')or 0);denom=float(g.square().sum())
	if basis is None or q==0:return{'available':False,'reason':str(space['summary'].get('reason')or'Q_ZERO'),'q_eff':q,'gradient_energy':_finite(denom),'ratio':None}
	basis=basis.to(device=g.device,dtype=g.dtype)
	if side=='output':projected=basis.t()@g
	elif side=='input':projected=g@basis
	else:raise ValueError(side)
	num=float(projected.square().sum());return{'available':True,'q_eff':q,'projected_energy':_finite(num),'gradient_energy':_finite(denom),'ratio':_finite(num/denom)if denom>1e-30 else None}
def _gradient_summary(g:torch.Tensor|None,spaces:dict,prefix:str)->dict:
	if g is None:return{'status':'unused_none','norm_frobenius':None,'rms':None,'nonzero_count':None,'projections':{}}
	gf=g.detach().float();norm=float(gf.norm());energy=float(gf.square().sum());nonzero_count=int(torch.count_nonzero(gf).item());status='nonzero'if norm>.0 and math.isfinite(norm)else'zero'if norm==.0 else'nonfinite';out={'status':status,'norm_frobenius':_finite(norm),'gradient_energy':_finite(energy),'rms':_finite(norm/math.sqrt(gf.numel())),'nonzero_count':nonzero_count,'numel':int(gf.numel()),'all_finite':bool(torch.isfinite(gf).all()),'projections':{}}
	for row_kind in('token','sequence'):out['projections'][f"output_{row_kind}"]=_projection_energy(gf,spaces[f"Z_{row_kind}"],'output');out['projections'][f"input_{row_kind}"]=_projection_energy(gf,spaces[f"H_{row_kind}"],'input')
	return out
def _gradient_accumulator(acc:dict,key:str)->dict:return acc.setdefault(key,{'sum':None,'nonzero_blocks':0,'zero_blocks':0,'none_blocks':0,'processed_blocks':0,'error_blocks':0,'errors':[]})
def _accumulate_gradient(acc:dict,key:str,g:torch.Tensor|None):
	item=_gradient_accumulator(acc,key);item['processed_blocks']+=1
	if g is None:item['none_blocks']+=1;return
	gf=g.detach().float().cpu()
	if item['sum']is None:item['sum']=torch.zeros_like(gf)
	item['sum'].add_(gf)
	if float(gf.norm())>.0:item['nonzero_blocks']+=1
	else:item['zero_blocks']+=1
def _accumulate_error(acc:dict,key:str,block_index:int,message:str):item=_gradient_accumulator(acc,key);item['error_blocks']+=1;item['errors'].append({'block':block_index,'error':message})
def _window_gradient_record(item:dict|None,g_count:int,spaces:dict,block_summaries:list[dict],key:str)->dict:
	if item is None:return{'status':'not_processed','g':g_count}
	total=item.get('sum')
	if total is None:return{'status':'unused_all_blocks','g':g_count,'nonzero_blocks':item['nonzero_blocks'],'zero_blocks':item['zero_blocks'],'none_blocks':item['none_blocks'],'errors':item['errors']}
	mean_g=total/float(g_count);complete=item['processed_blocks']==g_count and item['error_blocks']==0;summary=_gradient_summary(mean_g,spaces,key);summary.update({'g':g_count,'window_complete':complete,'processed_blocks':item['processed_blocks'],'error_blocks':item['error_blocks'],'average_definition':'G_window_mean=(1/g)*sum_b G_b; None/unused successfully processed block contributes zero; incomplete/error windows are explicitly flagged','norm_of_window_sum':_finite(total.norm()),'norm_of_window_mean':summary['norm_frobenius'],'mean_block_frobenius':_finite(sum(r['losses'].get(key,{}).get('norm_frobenius')or .0 for r in block_summaries)/float(g_count)),'nonzero_blocks':item['nonzero_blocks'],'zero_blocks':item['zero_blocks'],'none_blocks':item['none_blocks'],'errors':item['errors']})
	for proj_name in('output_token','output_sequence','input_token','input_sequence'):
		vals=[]
		for block in block_summaries:
			loss=block['losses'].get(key)
			if not loss:continue
			p=loss.get('projections',{}).get(proj_name,{})
			if p.get('available')and p.get('ratio')is not None:vals.append(p['ratio'])
		summary['projections'][proj_name]['mean_of_block_ratios']=_finite(sum(vals)/len(vals))if vals else None;summary['projections'][proj_name]['block_ratio_n']=len(vals)
	return summary
def _parse_cfg_overrides(blob:dict,items:list[str])->tuple[dict,list[dict]]:
	cfg=config_from_checkpoint(blob.get('cfg'));values=dict(vars(cfg));applied=[]
	for item in items:
		if'='not in item:raise SystemExit(f"--set 需要 KEY=VALUE: {item}")
		key,raw=item.split('=',1)
		if key not in MJEPAConfig.__dataclass_fields__:raise SystemExit(f"unknown cfg key: {key}")
		current=getattr(cfg,key)
		try:
			if isinstance(current,bool):value=raw.strip().lower()in('1','true','yes','on')
			elif isinstance(current,int):value=int(raw)
			elif isinstance(current,float):value=float(raw)
			elif current is None:
				lowered=raw.strip().lower()
				if lowered in('none','null'):value=None
				else:
					try:value=float(raw)if'.'in raw or'e'in raw.lower()else int(raw)
					except ValueError:value=raw
			elif isinstance(current,(tuple,list)):pieces=[x.strip()for x in raw.split(',')if x.strip()];value=tuple(float(x)if'.'in x or'e'in x.lower()else int(x)for x in pieces)
			else:value=raw
		except ValueError as exc:raise SystemExit(f"cannot parse --set {item}: {exc}")from exc
		values[key]=value;applied.append({'key':key,'from':current,'to':value})
	return values,applied
def main(argv=None)->int:
	ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('ckpt',help='checkpoint path (read-only)');ap.add_argument('manifest',help='JSON manifest containing an eval list');ap.add_argument('--output',required=True,help='local/remote JSON output path');ap.add_argument('--samples',type=int,default=4,help='B=1 microbatches in the single simulated window (g; default 4)');ap.add_argument('--seed',type=int,default=123);ap.add_argument('--step',type=int,default=None,help='replay step for schedules; default: checkpoint step when present');ap.add_argument('--total-steps',type=int,default=None,help='schedule denominator; None passes None to model (late/default gates)');ap.add_argument('--set',action='append',default=[],metavar='KEY=VALUE',help='in-memory cfg override before model construction; repeatable');args=ap.parse_args(argv)
	if args.samples<1:raise SystemExit('--samples/g must be positive')
	if not torch.cuda.is_available():raise SystemExit('this probe requires CUDA; no CPU fallback is intended for the 0.3B model')
	if args.total_steps is not None and args.total_steps<=0:raise SystemExit('--total-steps must be positive')
	torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed);torch.backends.cuda.matmul.allow_tf32=True;device=torch.device('cuda');blob=load_blob(args.ckpt);checkpoint_step=step_of(blob);replay_step=args.step if args.step is not None else checkpoint_step;cfg_values,overrides=_parse_cfg_overrides(blob,args.set);probe_blob=dict(blob);probe_blob['cfg']=cfg_values;cfg,tok,model=build_model(probe_blob,device,eval_mode=False);model.to(dtype=torch.bfloat16);model.train();raw=model;encoder=raw.text_online;head=encoder.head;head_weight=getattr(head,'weight',None);can_grad=bool(head_weight is not None and head_weight.requires_grad);pad_id,mask_id=tok.pad_id,tok.mask_id;input_dtype=next(encoder.parameters()).dtype;weight_summary=_weight_stats(head);frontend_norm=_frontend_norm_stats(encoder);captured={};handles=[]
	if head_weight is not None or isinstance(head,torch.nn.Identity):
		def _pre_hook(_module,hook_args):
			if'H'not in captured:x=hook_args[0];captured['H']=x.detach()if torch.is_tensor(x)else None
		def _forward_hook(_module,_args,output):
			if'Z'not in captured:captured['Z']=output.detach()if torch.is_tensor(output)else None
		handles.append(head.register_forward_pre_hook(_pre_hook));handles.append(head.register_forward_hook(_forward_hook))
	manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
	if not manifest.get('eval'):raise SystemExit('manifest has no eval specs')
	gen=mixture_iterator(manifest['eval'],tok,pad_id,cfg.text_len,cfg.image_size,seed=args.seed,shuffle_buffer=0,include_source=True,augment=False);raw._reset_ac_buffer();block_records=[];grad_accum={};stored_rows={f"{name}_{kind}":[]for name in('H','Z')for kind in('token','sequence')}
	try:
		for index in range(args.samples):
			item=next(gen);img,ids=item[0],item[1];source=next((x for x in item[2:]if isinstance(x,str)),None)
			if torch.as_tensor(ids).ndim!=1:raise RuntimeError('expected one 1D text sample per B=1 microbatch')
			if img.ndim==3:img=img.unsqueeze(0)
			elif img.ndim!=4 or img.shape[0]!=1:raise RuntimeError(f"unexpected image batch shape {tuple(img.shape)}")
			img=img.to(device=device,dtype=input_dtype);ids=torch.as_tensor(ids).unsqueeze(0).to(device);valid=ids!=pad_id;captured.clear();raw.zero_grad(set_to_none=True)
			with maybe_autocast(device):total,parts,stats,contrib,weighted=raw(img,ids,pad_id=pad_id,mask_id=mask_id,step=replay_step,total_steps=args.total_steps,diagnostics=False,return_contrib=True,return_weighted=True)
			h=captured.get('H');z=captured.get('Z')
			if h is None or z is None:raise RuntimeError('clean text head H/Z were not captured; first online text call changed')
			h_rows=_rows_from_tokens(h,valid);z_rows=_rows_from_tokens(z,valid);spaces={};rep_summary={}
			for(name,rows)in(('H',h_rows),('Z',z_rows)):
				rep_summary[name]={}
				for kind in('token','sequence'):
					space=_covariance_space(rows[kind]);spaces[f"{name}_{kind}"]=space;rep_summary[name][kind]=space['summary']
					if rows[kind].numel():stored_rows[f"{name}_{kind}"].append(rows[kind].detach().float().cpu())
			loss_values={key:_finite(value.detach())for(key,value)in weighted.items()};loss_records={}
			for key in sorted(weighted):
				value=weighted[key];scalar=float(value.detach())
				if scalar==.0:loss_records[key]={'status':'skipped_zero_weighted_value','weighted_value':scalar,'norm_frobenius':None,'rms':None,'projections':{}};continue
				if not can_grad:loss_records[key]={'status':'skipped_no_trainable_W','weighted_value':scalar,'norm_frobenius':None,'rms':None,'projections':{}};continue
				g=None;gs=None
				if not value.requires_grad:loss_records[key]=_gradient_summary(g,spaces,key);loss_records[key]['status']='loss_does_not_require_grad';loss_records[key]['weighted_value']=scalar;_accumulate_gradient(grad_accum,key,None);continue
				try:gs=torch.autograd.grad(value,[head_weight],retain_graph=True,allow_unused=True);g=gs[0];record=_gradient_summary(g,spaces,key);record['weighted_value']=scalar;loss_records[key]=record;_accumulate_gradient(grad_accum,key,g)
				except RuntimeError as exc:message=str(exc)[:500];loss_records[key]={'status':'autograd_error','weighted_value':scalar,'error':message,'projections':{}};_accumulate_error(grad_accum,key,index,message)
				del g,gs
			g=None;gs=None;total_scalar=float(total.detach())
			if can_grad:
				try:gs=torch.autograd.grad(total,[head_weight],retain_graph=False,allow_unused=True);g=gs[0];record=_gradient_summary(g,spaces,'total');record['total_value']=total_scalar;loss_records['total']=record;_accumulate_gradient(grad_accum,'total',g)
				except RuntimeError as exc:message=str(exc)[:500];loss_records['total']={'status':'autograd_error','total_value':total_scalar,'error':message,'projections':{}};_accumulate_error(grad_accum,'total',index,message)
				del g,gs
			else:loss_records['total']={'status':'skipped_no_trainable_W','total_value':total_scalar,'projections':{}}
			weighted_sum=float(sum(loss_values.values()));block={'block_index':index,'source':source,'n_tokens_nonpad':int(valid.sum().item()),'n_sequences':int(valid.any(dim=1).sum().item()),'total_value':total_scalar,'weighted_value_sum':weighted_sum,'total_minus_detached_weighted_sum':_finite(total_scalar-weighted_sum),'representations':rep_summary,'losses':loss_records};block_records.append(block);active={k:round(v.get('norm_frobenius'),6)for(k,v)in loss_records.items()if v.get('norm_frobenius')is not None};print(json.dumps({'block':index,'tokens':block['n_tokens_nonpad'],'total':total_scalar,'W_grad_norms':active},ensure_ascii=False),flush=True);del total,parts,stats,contrib,weighted,loss_values,loss_records;del h,z,h_rows,z_rows,spaces,rep_summary;raw.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
	finally:
		for handle in handles:handle.remove()
	window_spaces={};window_rep={}
	for name in('H','Z'):
		window_rep[name]={}
		for kind in('token','sequence'):
			key=f"{name}_{kind}";rows_list=stored_rows[key];rows=torch.cat(rows_list,dim=0).to(device)if rows_list else torch.empty(0,0)
			if rows.numel()==0:rows=torch.empty(0,0,device=device)
			space=_covariance_space(rows);window_spaces[key]=space;window_rep[name][kind]=space['summary'];del rows
		gc.collect();torch.cuda.empty_cache()
	all_keys=sorted(set([k for block in block_records for k in block['losses']]+list(grad_accum)));window_losses={}
	for key in all_keys:window_losses[key]=_window_gradient_record(grad_accum.get(key),args.samples,window_spaces,block_records,key)
	nonzero_losses=[k for(k,v)in window_losses.items()if v.get('nonzero_blocks',0)>0];unused_losses=[k for(k,v)in window_losses.items()if v.get('none_blocks',0)>0 and v.get('nonzero_blocks',0)==0];output={'schema':SCHEMA,'scope':'Single simulated optimizer window; B=1 microbatches, raw._reset_ac_buffer once. Per-block gradients are unscaled dL_b/dW; window mean is (1/g)sum_b G_b. No clipping, optimizer.step, backward accumulation, EMA commit, memory commit, checkpoint write or causal/Adam-update interpretation.','low_energy_interpretation':'Only projection energy onto smallest reliable centered covariance eigenvectors. Not information recovery, null-space membership, parameter reachability, Fisher information, Adam update direction or causal evidence.','ckpt':str(args.ckpt),'manifest':str(args.manifest),'checkpoint_step':checkpoint_step,'replay_step':replay_step,'total_steps':args.total_steps,'schedule_semantics':'explicit total_steps'if args.total_steps is not None else'None passed to model: curriculum/PAC late/default behavior, not checkpoint history','seed':args.seed,'data':{'split':'eval','augment':False,'shuffle_buffer':0,'batch_size':1,'sources_included':True},'g':args.samples,'window_count':1,'cfg_overrides_in_memory':overrides,'model':{'dim':int(cfg.dim),'hidden_dim_cfg':int(cfg.hidden_dim),'text_len':int(cfg.text_len),'image_size':int(cfg.image_size),'model_dtype_after_load':'bfloat16','train_mode':True,'global_micro_step_passed':None},'text_frontend_norm':frontend_norm,'W':weight_summary,'window_representations_pooled_rows':window_rep,'window_losses':window_losses,'losses_with_any_nonzero_W_gradient':nonzero_losses,'losses_unused_on_all_blocks':unused_losses,'blocks':block_records,'argv':sys.argv,'repo_root':str(_REPO_ROOT)};output_path=Path(args.output);output_path.parent.mkdir(parents=True,exist_ok=True);output_path.write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps({'output':str(output_path),'g':args.samples,'W_kind':weight_summary.get('kind'),'nonzero_losses':nonzero_losses,'total_window':window_losses.get('total',{})},ensure_ascii=False,indent=2)[:12000],flush=True);return 0
if __name__=='__main__':raise SystemExit(main())