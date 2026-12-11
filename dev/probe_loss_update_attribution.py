'G1: per-loss parameter gradients on fixed real batches.\n\nUsage:\n  python dev/probe_loss_update_attribution.py CKPT MANIFEST --output out.json\n\nRead-only with respect to model/optimizer state and checkpoints. One forward\ngraph is retained while each actual weighted contribution is differentiated for\nrepresentative frontend/core parameters. Full-trainable-param gradient norms are\ncomputed only for selected losses to bound representative-layer bias.\n\nThe saved optimizer state is Adafactor second-moment history, not a per-loss\nupdate decomposition. This script therefore does NOT claim historical Adam\nupdate attribution. It reports gradient norms, pairwise cosines, negative\ngradient vs total-gradient cosine, and parameter-group totals on the replayed\nbatch. A separate counterfactual update can be obtained by stepping a cloned\noptimizer after supplying a chosen gradient, but is intentionally not done here.\n';import argparse,json,math,sys;from pathlib import Path;import torch;sys.path.insert(0,str(Path(__file__).resolve().parents[1]));from dev.common.ckpt import build_model,load_blob,step_of;from model.config import MJEPAConfig;from data_prepare.hf_datasets import mixture_iterator;from training.losses import maybe_autocast;from training.train import make_optimizer,build_optimizer;from copy import deepcopy
def _cos(a,b,eps=1e-12):
	if a is None or b is None or a.numel()==0 or b.numel()==0:return None
	A,B=float(a.norm()),float(b.norm())
	if A<=eps or B<=eps:return None
	return float(torch.dot(a,b)/(A*B))
def _param_map(raw):
	out={}
	for A in('image_online','text_online'):
		enc=getattr(raw,A)
		if getattr(enc.frontend,'blocks',None):out[f"{A}.frontend.last"]=enc.frontend.blocks[-1].mlp[-1].weight
		B=getattr(enc,'core',None)
		if B is not None and getattr(B,'blocks',None):out[f"{A}.core.last"]=B.blocks[-1].mlp[-1].weight
	C=getattr(raw,'shared_online',None)
	if C is not None and getattr(C,'blocks',None):out['shared.core.last']=C.blocks[-1].mlp[-1].weight
	return out
def _param_groups(raw):
	B,C=[],set()
	for(name,p)in raw.named_parameters():
		if id(p)in C or not p.requires_grad:continue
		C.add(id(p));B.append((name,p))
	def A(predicate):return[(name,p)for(name,p)in B if predicate(name)]
	D={'shared_core':A(lambda n:n.startswith('shared_online.')or'.core.'in n and not n.startswith(('image_online','text_online'))),'image_input_frontend':A(lambda n:n.startswith(('image_online.patch_embed.','image_online.frontend.','image_online.embedding.','image_online.embed_proj.','image_online.pos_embed'))),'text_input_frontend':A(lambda n:n.startswith(('text_online.patch_embed.','text_online.frontend.','text_online.embedding.','text_online.embed_proj.','text_online.pos_embed'))),'image_head':A(lambda n:n.startswith('image_online.head.')),'text_head':A(lambda n:n.startswith('text_online.head.')),'txt_from_img_reader':A(lambda n:n.startswith('txt_from_img.')),'text_decoder':A(lambda n:n.startswith('text_decoder.'))};return D
def main(argv=None):
	A=argparse.ArgumentParser(description=__doc__);A.add_argument('ckpt');A.add_argument('manifest');A.add_argument('--seed',type=int,default=123);A.add_argument('--samples',type=int,default=2);A.add_argument('--step',type=int,default=30);A.add_argument('--total-steps',type=int,default=100);A.add_argument('--full-norm-losses',default='token_center_anchor,recon,jepa');A.add_argument('--optim',default='adamw8bit');A.add_argument('--update-losses',default='token_center_anchor,recon,cross,jepa,psi_h_var');A.add_argument('--set',action='append',default=[],metavar='KEY=VALUE',help='in-memory cfg override for counterfactual replay; repeatable');A.add_argument('--training-loss-mode',action='store_true',help='use model.train() and reset step buffers per sample; needed for current-microbatch grouped within-PR/energy losses. No optimizer step or EMA commit is performed');A.add_argument('--output',required=True);a=A.parse_args(argv)
	if not torch.cuda.is_available():raise SystemExit('需要 CUDA；模型按 bf16 加载，梯度统计转 fp32')
	device=torch.device('cuda');blob=load_blob(a.ckpt);cfg,tok,model=build_model(blob,device,eval_mode=False)
	for item in a.set:
		if'='not in item:raise SystemExit(f"--set 需要 KEY=VALUE: {item}")
		key,K=item.split('=',1)
		if key not in MJEPAConfig.__dataclass_fields__:raise SystemExit(f"unknown cfg key: {key}")
		current=getattr(cfg,key,getattr(MJEPAConfig(),key))
		if isinstance(current,bool):value=K.lower()in('1','true','yes')
		elif isinstance(current,int):value=int(K)
		elif isinstance(current,float):value=float(K)
		else:value=K
		setattr(cfg,key,value)
	model.to(dtype=torch.bfloat16)
	if a.training_loss_mode:model.train()
	else:model.eval()
	raw=model;pad_id=tok.pad_id;m=json.loads(Path(a.manifest).read_text(encoding='utf-8'));n=mixture_iterator(m['eval'],tok,pad_id,cfg.text_len,cfg.image_size,seed=a.seed,shuffle_buffer=0,include_source=True,augment=False);F=_param_map(raw);H=list(F);o=[F[k]if F[k].requires_grad else None for k in H];L=[p for p in raw.parameters()if p.requires_grad];T=_param_groups(raw);M=make_optimizer(raw,.0002,a.optim)
	if blob.get('optimizer'):M.load_state_dict(blob['optimizer'])
	q={x.strip()for x in a.full_norm_losses.split(',')if x.strip()};z={x.strip()for x in a.update_losses.split(',')if x.strip()}
	if hasattr(raw,'_paired_contrast_rows'):raw._paired_contrast_rows=[]
	samples=[]
	for Y in range(a.samples):
		U,ids,r=next(n);U=U.unsqueeze(0).to(device,dtype=torch.bfloat16);ids=torch.as_tensor(ids).unsqueeze(0).to(device);raw.zero_grad(set_to_none=True)
		if a.training_loss_mode:raw._reset_ac_buffer()
		with maybe_autocast(device):V,B,s,t,I=raw(U,ids,pad_id=pad_id,mask_id=tok.mask_id,step=a.step,total_steps=a.total_steps,diagnostics=bool(a.training_loss_mode),return_contrib=True,return_weighted=True)
		keys=[k for(k,v)in I.items()if k in{'jepa','recon','cross','cross_pred','token_spectral','escape_loss','align_higher','token_trace_norm','token_mpr','token_within','token_within_pr','token_within_energy','token_pos_pr','token_pos_energy','token_center_anchor','token_center_pr','token_c9','token_c10','token_c17','token_c17_img','gram_anchor','psi_readout','native_pool','native_pool_residual','native_token','psi_var','psi_h_var','psi_h_cov','score_dsm','score_anchor'}];grads={};Z={}
		for key in keys:
			try:b=[(i,p)for(i,p)in enumerate(o)if p is not None];N=torch.autograd.grad(I[key],[p for(A,p)in b],retain_graph=True,allow_unused=True);c={i:g for((i,A),g)in zip(b,N)};grads[key]={name:None if c.get(i)is None else c[i].detach().float().reshape(-1).cpu()for(i,(name,A))in enumerate(F.items())}
			except RuntimeError as O:Z[key]=str(O)[:300]
		C={};P={};Q={}
		for key in sorted(q&set(I)):
			try:
				N=torch.autograd.grad(I[key],L,retain_graph=True,allow_unused=True);u=sum(float(g.detach().float().square().sum())for g in N if g is not None);Q[key]=math.sqrt(u);d={id(p):g.detach().float()for(p,g)in zip(L,N)if g is not None};C[key]={};P[key]={}
				for(R,items)in T.items():J=[d[id(p)].reshape(-1).cpu()for(A,p)in items if id(p)in d];W=torch.cat(J)if J else None;C[key][R]=W;P[key][R]=None if W is None else float(W.norm())
			except RuntimeError as O:Q[key]={'error':str(O)[:200]};P[key]={'error':str(O)[:200]}
		e=torch.autograd.grad(V,L,retain_graph=False,allow_unused=True);S={id(p):g.detach().float()for(p,g)in zip(L,e)if g is not None};v={name:None if id(F[name])not in S else S[id(F[name])].reshape(-1).cpu()for name in H};X={}
		for(R,items)in T.items():J=[S[id(p)].reshape(-1).cpu()for(A,p)in items if id(p)in S];X[R]=torch.cat(J)if J else None
		f={};g={}
		for(key,w)in C.items():f[key]={name:_cos(A,X.get(name))for(name,A)in w.items()}
		for(D,E)in(('token_spectral','recon'),('token_spectral','jepa'),('token_spectral','cross'),('escape_loss','recon'),('escape_loss','jepa'),('align_higher','recon'),('align_higher','jepa'),('recon','jepa')):
			if D not in C or E not in C:continue
			g[f"{D}__{E}"]={name:_cos(C[D][name],C[E].get(name))for name in T}
		x='shared.core.last';h=F[x];j={}
		if h in M.state:
			p=h;state=deepcopy(M.state[p]);y=next(g for g in M.param_groups if any(q is p for q in g['params']))
			def A0(grad):
				if grad is None:return None
				q=torch.nn.Parameter(p.detach().clone());A=build_optimizer([q],y['lr'],a.optim);st=deepcopy(state);A.state[q]=st;q.grad=grad.detach().to(device=p.device,dtype=p.dtype).clone();B=q.detach().float().reshape(-1).clone();A.step();return(q.detach().float().reshape(-1)-B).cpu()
			j['status']='not_computed: saved quantized optimizer state is not safely portable to a cloned single-parameter optimizer'
		G={'sample_index':Y,'source':r,'total_loss':float(V.detach()),'contrib':{k:float(v)for(k,v)in t.items()},'representative_param_names':H,'grad_norm':{key:{name:None if A is None else float(A.norm())for(name,A)in A.items()}for(key,A)in grads.items()},'full_trainable_grad_norm':Q,'group_grad_norm':P,'group_cos_to_total':f,'group_pairwise_cos':g,'counterfactual_adafactor_update_shared':j,'cos_to_total_by_param':{key:{name:_cos(A.get(name),v.get(name))for name in H}for(key,A)in grads.items()},'pairwise_cos':{},'errors':Z};k=[k for k in keys if k in grads]
		for(i,D)in enumerate(k):
			for E in k[i+1:]:
				for name in H:
					l=_cos(grads[D].get(name),grads[E].get(name))
					if l is not None:G['pairwise_cos'][f"{D}__{E}"]=G['pairwise_cos'].get(f"{D}__{E}",{});G['pairwise_cos'][f"{D}__{E}"][name]=l
		G['anchor_info']={'c7_img_valid':B.get('token_center_anchor_valid_img'),'c7_txt_valid':B.get('token_center_anchor_valid_txt'),'c7_img_online_energy':B.get('token_center_anchor_online_energy_img'),'c7_txt_online_energy':B.get('token_center_anchor_online_energy_txt'),'c9':{key:float(value.detach().cpu())if torch.is_tensor(value)else value for(key,value)in B.items()if key.startswith('token_c9_')},'c10':{key:float(value.detach().cpu())if torch.is_tensor(value)else value for(key,value)in B.items()if key.startswith('token_c10_')},'c17':{key:float(value.detach().cpu())if torch.is_tensor(value)else value for(key,value)in B.items()if key.startswith('token_c17_')},'grouped_within':{key:float(value.detach().cpu())if torch.is_tensor(value)else value for(key,value)in s.items()if key.startswith('group_within_')},'within_parts':{key:float(value.detach().cpu())if torch.is_tensor(value)else value for(key,value)in B.items()if key in{'token_within_pr','token_within_pr_raw','token_within_energy','token_within_energy_raw'}}};samples.append(G);print(json.dumps({'sample':Y,'loss':G['total_loss'],'full_norms':Q,'c7':G['grad_norm'].get('token_center_anchor')},indent=2));del V,I,grads,e,C,X
	out={'schema':'g1_loss_gradients_v1','ckpt':a.ckpt,'checkpoint_step':step_of(blob),'seed':a.seed,'samples':a.samples,'step':a.step,'training_loss_mode':bool(a.training_loss_mode),'scope':'Replayed B=1 real batches in '+('train-loss mode with per-sample reset buffers; no optimizer or EMA step'if a.training_loss_mode else'eval/no-history mode')+'. Representative parameter gradients and selected full-trainable norms. No optimizer step or historical per-loss Adam decomposition. Cosine is not update causality.','samples_records':samples};Path(a.output).write_text(json.dumps(out,indent=2),encoding='utf-8');return 0
if __name__=='__main__':raise SystemExit(main())