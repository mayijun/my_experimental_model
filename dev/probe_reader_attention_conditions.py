'Read-only query-conditioning diagnostics for image-to-text attention.\n\nFor every text query i and image source j, compute per-head attention over\nvalid source tokens and compare:\n  * row entropy/max weight with the uniform-source distribution;\n  * attention variation among valid token positions of the same caption;\n  * caption-averaged maps for the same source across different captions;\n  * weighted V against the uniform mean of the same V (before reader.out).\n\nNo CE, source replacement, training, causal intervention or semantic grounding\nclaim is made.  Q/K/V projections follow CrossModalReader; Q adapter is applied.\n';from __future__ import annotations;import argparse,json,math,sys;from pathlib import Path;import torch,torch.nn.functional as F;sys.path.insert(0,str(Path(__file__).resolve().parents[1]));from data_prepare.hf_datasets import mixture_iterator;from dev.common.ckpt import text_content_mask;from inference.run import load_checkpoint
def mean_offdiag_cosine(x):
	if x.size(-2)<2:raise ValueError('pairwise cosine requires at least two rows')
	A=F.normalize(x.float(),dim=-1);B=A@A.transpose(-1,-2);n=x.size(-2);C=torch.diagonal(B,dim1=-2,dim2=-1).sum(-1);D=(B.sum(dim=(-2,-1))-C)/(n*(n-1));return float(D.mean())
def mean_tv_from_caption_mean(w):
	if w.size(-2)<2:raise ValueError('position variation requires at least two rows')
	A=w.float();B=A.mean(dim=-2,keepdim=True);C=.5*(A-B).abs().sum(dim=-1);return float(C.mean())
def attention_weights(q,k,source_valid,head_dim):
	A=torch.einsum('hqd,chsd->chqs',q,k)/math.sqrt(head_dim);A=A.masked_fill(~source_valid[:,None,None,:],float('-inf'))
	if(~source_valid.any(dim=1)).any():raise ValueError('every source needs at least one valid token')
	return A.softmax(dim=-1)
def weighted_v(w,v):return torch.einsum('chqs,chsd->chqd',w,v)
def uniform_v_baseline(v,source_valid):weights=source_valid[:,None,:,None].to(v.dtype);A=source_valid.sum(dim=1)[:,None,None].to(v.dtype);return(v*weights).sum(dim=2)/A.clamp_min(1)
def rms_per_cell(x,valid_q):A=x[:,:,valid_q,:].float();return A.square().mean(dim=(1,2,3)).sqrt()
def summarize_matrix(x):x=x.float();return{'mean':float(x.mean()),'median':float(x.median()),'min':float(x.min()),'max':float(x.max())}
def parse_args(argv=None):A=argparse.ArgumentParser(description=__doc__);A.add_argument('ckpt');A.add_argument('manifest');A.add_argument('--skips',default='0,32');A.add_argument('--candidates',type=int,default=32);A.add_argument('--seed',type=int,default=123);A.add_argument('--shuffle-buffer',type=int,default=0);A.add_argument('--candidate-batch',type=int,default=8);A.add_argument('--output',required=True,help='summary JSON');A.add_argument('--features-dir',required=True,help='per-window .pt tensors');return A.parse_args(argv)
def main(argv=None):
	args=parse_args(argv)
	if not torch.cuda.is_available():raise SystemExit('CUDA required')
	device=torch.device('cuda');model,cfg,tok=load_checkpoint(args.ckpt,device);model.eval();pad_id,Y=tok.pad_id,tok.mask_id;manifest=json.loads(Path(args.manifest).read_text());dtype=next(model.image_online.parameters()).dtype;reader=model.txt_from_img
	if getattr(reader,'q_adapter',None)is None and cfg.cross_txt_q_adapter!='none':raise RuntimeError('configured q adapter was not constructed')
	dim,E=cfg.dim,reader.heads;head_dim=dim//E
	if head_dim*E!=dim:raise ValueError('reader dim/heads mismatch')
	Path(args.features_dir).mkdir(parents=True,exist_ok=True);output={'schema':'reader-attention-conditions/v1','ckpt':args.ckpt,'candidates':args.candidates,'seed':args.seed,'pooling':'valid text positions; per-head source distributions','output_basis':'weighted V before reader.out, not decoder CE','windows':{}}
	for skip in[int(x)for x in args.skips.split(',')if x.strip()]:
		Z=mixture_iterator(manifest['eval'],tok,pad_id,cfg.text_len,cfg.image_size,seed=args.seed,shuffle_buffer=args.shuffle_buffer,include_source=True,augment=False)
		for h in range(skip):next(Z)
		P,ids,K,Q,a=[],[],[],[],[]
		with torch.no_grad():
			while len(P)<args.candidates:
				j,text_ids,l=next(Z);text_ids=torch.as_tensor(text_ids).unsqueeze(0).to(device);valid=text_ids!=pad_id;R=text_content_mask(text_ids,tok,pad_id);m=R.to(torch.long).cumsum(dim=1)-1;target=R&(m[0]%2==1)&(R.sum()>=4)
				if int(target.sum())==0:continue
				P.append(j.unsqueeze(0).to(device,dtype=dtype));ids.append(text_ids);K.append(valid);Q.append(target);a.append(l)
			source_z=[model.image_online(A)for A in P];I,L,G=[],[],[]
			for(z,n)in source_z:k=F.linear(z,reader.qkv.weight[dim:2*dim],reader.qkv.bias[dim:2*dim]);v=F.linear(z,reader.qkv.weight[2*dim:],reader.qkv.bias[2*dim:]);I.append(k[0].view(-1,E,head_dim).transpose(0,1).float());L.append(v[0].view(-1,E,head_dim).transpose(0,1).float());G.append(n[0].to(device))
			I=torch.stack(I);L=torch.stack(L);G=torch.stack(G);b=G.sum(dim=1)
			for mode in('context','allmask'):
				C=torch.zeros(args.candidates,args.candidates);S=torch.zeros_like(C);M=torch.zeros_like(C);N=torch.zeros_like(C);O=torch.zeros_like(C);T=torch.zeros_like(C);U=torch.zeros_like(C);J=torch.zeros(args.candidates,args.candidates,E,I.size(2))
				for i in range(args.candidates):
					V=ids[i].clone()
					if mode=='allmask':V[K[i]]=Y
					else:V[Q[i]]=Y
					q,h=model.text_online(V,pad_id=pad_id)
					if reader.q_adapter is not None:q=reader.q_adapter(q)
					W=F.linear(q,reader.qkv.weight[:dim],reader.qkv.bias[:dim]);W=W[0].view(-1,E,head_dim).transpose(0,1).float();valid_q=K[i][0]
					for A in range(0,args.candidates,args.candidate_batch):B=min(A+args.candidate_batch,args.candidates);o=I[A:B];c=L[A:B];count=B-A;d=G[A:B];w=attention_weights(W,o,d,head_dim);H=w[:,:,valid_q,:];A1=int(valid_q.sum());ent=-(H*H.clamp_min(1e-12).log()).sum(-1);p=torch.log(b[A:B].float().clamp_min(2));C[i,A:B]=(ent/p[:,None,None]).mean(dim=(1,2)).cpu();S[i,A:B]=H.max(-1).values.mean(dim=(1,2)).cpu();M[i,A:B]=torch.tensor([mean_offdiag_cosine(H[A])for A in range(count)]);N[i,A:B]=torch.tensor([mean_tv_from_caption_mean(H[A])for A in range(count)]);r=H.mean(dim=2);J[i,A:B]=r.cpu();X=weighted_v(w,c);s=uniform_v_baseline(c,d);e=s[:,:,None,:].expand_as(X);f=rms_per_cell(X,valid_q);g=rms_per_cell(e,valid_q);t=rms_per_cell(X-e,valid_q);T[i,A:B]=f.cpu();U[i,A:B]=g.cpu();O[i,A:B]=(t/(.5*(f+g)).clamp_min(1e-06)).cpu()
					print(f"skip={skip} mode={mode} query={i+1}/{args.candidates}",flush=True)
				D=torch.arange(args.candidates);u=C[D,D];x=torch.tensor([mean_offdiag_cosine(J[:,A].permute(1,0,2))for A in range(args.candidates)]);y=torch.tensor([mean_tv_from_caption_mean(J[:,A].permute(1,0,2))for A in range(args.candidates)]);A0=torch.tensor([mean_offdiag_cosine(J[i].permute(1,0,2))for i in range(args.candidates)]);metrics={'attention_normalized_entropy':summarize_matrix(C),'attention_max_weight':summarize_matrix(S),'within_caption_position_cosine':summarize_matrix(M),'within_caption_position_tv_from_mean':summarize_matrix(N),'weighted_v_minus_uniform_relative_rms':summarize_matrix(O),'weighted_v_rms':summarize_matrix(T),'uniform_v_rms':summarize_matrix(U),'same_source_across_caption_cos':summarize_matrix(x),'same_source_across_caption_tv_from_mean':summarize_matrix(y),'same_caption_across_source_cos':summarize_matrix(A0),'own_source':{'normalized_entropy_mean':float(u.mean()),'position_cosine_mean':float(M[D,D].mean()),'position_tv_mean':float(N[D,D].mean()),'output_delta_mean':float(O[D,D].mean())}};output['windows'].setdefault(str(skip),{})[mode]=metrics;blob={'schema':'reader-attention-conditions/v1','skip':skip,'mode':mode,'sources':a,'source_counts':b.cpu(),'source_valid':G.cpu(),'query_valid':torch.cat(K).cpu(),'target_valid':torch.cat(Q).cpu(),'wbar':J,'entropy':C,'max_weight':S,'position_cosine':M,'position_tv':N,'output_delta':O,'actual_v_rms':T,'uniform_v_rms':U,'boundary':'Descriptive attention geometry only; no causal or grounding claim.'};torch.save(blob,Path(args.features_dir)/f"skip{skip}_{mode}.pt")
		Path(args.output).write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n');print('WROTE',args.output,flush=True)
	output['boundary']='Near-uniform weights and small caption/source map differences do not prove zero query conditioning at every token/head; large differences do not prove correct grounding or CE benefit. Uniform-V is a same-V no-selection baseline, not a causal zero-source or learned pooling counterfactual. Fixed windows, one checkpoint, per-head distributions and pre-W_O values; no training.';Path(args.output).write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()