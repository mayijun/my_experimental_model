'通用逐层表征探针：定位塌缩发生在 patch/embedding、哪些 block、还是 pooling/投影。\n\n用法（远程 GPU，与训练并存时建议 --batch-size 1 --samples 4 --no-compile）：\n  PYTHONPATH=. .venv/bin/python dev/probe_layer_representations.py       --ckpt /path/to/ckpt.pt --manifest /path/to/manifest.json       --samples 4 --batch-size 1 --device cuda --dtype bf16\n\n也支持 --synthetic（无需 manifest/tokenizer，固定随机图像与 token id），用于纯权重路径\n对照；但真实图文 batch 才能反映训练数据上的跨样本几何。\n\n只读 ckpt；不构建 target/anchor/decoder/velocity，不修改模型或训练状态。\n';from __future__ import annotations;import argparse,json,math,sys;from pathlib import Path;import torch,torch.nn.functional as F;sys.path.insert(0,str(Path(__file__).resolve().parents[1]));from model import ImageEncoder,TextEncoder;from model.config import config_from_checkpoint;from data_prepare.hf_datasets import mixture_iterator,real_batch_fn;from dev.common.ckpt import restore_tok
def canon(k:str)->str:return k.replace('._orig_mod.','.').replace('_orig_mod.','')
def load_sd(path:str):blob=torch.load(path,map_location='cpu',weights_only=False);sd={canon(k):v for(k,v)in blob['model'].items()};return blob,sd
def subset_state(sd,prefix):
	out={}
	for(k,v)in sd.items():
		if k.startswith(prefix+'.'):out[k[len(prefix)+1:]]=v
	return out
@torch.no_grad()
def repr_stats(x:torch.Tensor):
	A=x.detach().float()
	if A.ndim==2:A=A.unsqueeze(1)
	B,D,Q=A.shape;R=float(A.pow(2).mean().sqrt());S=float(A.std(dim=-1).mean());T=float(A.reshape(B*D,Q).std(dim=0).mean())if B*D>1 else float('nan')
	if D>1:
		y=F.normalize(A,dim=-1)
		if D>128:idx=torch.linspace(0,D-1,128,device=A.device).long();H=y[:,idx]
		else:H=y
		I=torch.einsum('bnd,bmd->bnm',H,H);n=I.size(-1);U=(I.sum(dim=(-1,-2))-n)/max(n*(n-1),1);J=float(U.mean())
	else:J=float('nan')
	E=A.mean(dim=1);V=float(E.std(dim=0).mean())if B>1 else float('nan');W=float(E.norm(dim=-1).mean())
	if B>1:K=F.normalize(E,dim=-1);L=K@K.t();M=float((L.sum()-L.diagonal().sum())/(B*(B-1)));N=E-E.mean(dim=0,keepdim=True);X=N@N.t();C=torch.linalg.eigvalsh(X).clamp_min(0).flip(0);G=float(C.sum());O=G*G/float((C*C).sum())if float((C*C).sum())>0 else .0;P=float(C[0]/G)if G>0 else float('nan')
	else:M=O=P=float('nan')
	return dict(rms=R,dim_std=S,token_std=T,token_cos=J,pooled_std=V,pooled_norm=W,cross_cos=M,sample_pr=O,sample_top1=P)
def fmt(st):return f"rms={st["rms"]:.3e} tokstd={st["token_std"]:.3e} tokcos={st["token_cos"]:+.4f} pstd={st["pooled_std"]:.3e} pcos={st["cross_cos"]:+.4f} pPR={st["sample_pr"]:.2f} pTop1={st["sample_top1"]:.1%}"
def run_modality(name,enc,batches,device,capture_blocks=True):
	print(f"\n=== {name} 逐层表征（{len(batches)} 个 batch；block 指标为各 batch 均值）===");rows=[];D=[]
	def J(i):
		def A(module,args,out):x=args[0];A=out-x;rec={'layer':i,'x':repr_stats(x),'out':repr_stats(out),'delta_rms':float(A.float().pow(2).mean().sqrt()),'delta_rel':float(A.float().pow(2).mean().sqrt()/x.float().pow(2).mean().sqrt().clamp_min(1e-12))};rows.append(rec)
		return A
	if capture_blocks:
		for(i,K)in enumerate(enc.frontend.blocks):D.append(K.register_forward_hook(J(i)))
	B={}
	def L(module,args,out):B['pre']=repr_stats(args[0]);B['post']=repr_stats(out)
	D.append(enc.frontend.norm.register_forward_hook(L));enc.eval();E=[]
	for G in batches:
		if name=='image':M=G;H,valid=enc(M)
		else:ids,pad_id=G;H,valid=enc(ids,pad_id=pad_id)
		E.append((H,valid))
	for h in D:h.remove()
	F={}
	for I in rows:F.setdefault(I['layer'],[]).append(I)
	print(f"{"layer":>5s} {"drms/x":>8s} {"out_rms":>9s} {"tokstd":>9s} {"tokcos":>8s} {"pstd":>9s} {"pcos":>8s} {"pPR":>6s} {"pTop1":>7s}")
	for i in sorted(F):
		N=F[i]
		def A(path):
			B=[]
			for C in N:
				A=C
				for p in path.split('.'):A=A[p]
				if A==A and math.isfinite(A):B.append(A)
			return sum(B)/len(B)if B else float('nan')
		print(f"{i:5d} {A("delta_rel"):8.3f} {A("out.rms"):9.3e} {A("out.token_std"):9.3e} {A("out.token_cos"):+8.4f} {A("out.pooled_std"):9.3e} {A("out.cross_cos"):+8.4f} {A("out.sample_pr"):6.2f} {A("out.sample_top1"):7.1%}")
	if B:print(f"  frontend.norm PRE : {fmt(B["pre"])}");print(f"  frontend.norm POST: {fmt(B["post"])}")
	C=torch.cat([x[0].float()for x in E],0);O=C.std(dim=(0,1)).mean()if C.size(0)>1 else float('nan');print(f"  core output Z [B,N,d]={tuple(C.shape)}: z_std(dim=(0,1) mean)={float(O):.4e}");print(f"  FINAL Z: {fmt(repr_stats(C))}");return E
def main():
	A=argparse.ArgumentParser(description=__doc__);A.add_argument('--ckpt',required=True);A.add_argument('--manifest',default='');A.add_argument('--samples',type=int,default=4);A.add_argument('--batch-size',type=int,default=1);A.add_argument('--device',default='cuda'if torch.cuda.is_available()else'cpu');A.add_argument('--dtype',choices=['bf16','fp32'],default='bf16');A.add_argument('--synthetic',action='store_true');A.add_argument('--seed',type=int,default=123);A.add_argument('--text-len',type=int,default=0,help='0=用 cfg.text_max_len');args=A.parse_args();blob,sd=load_sd(args.ckpt);M=blob['cfg'];cfg=config_from_checkpoint(M)
	if args.text_len:cfg.text_max_len=args.text_len
	device=torch.device(args.device);dtype=torch.bfloat16 if args.dtype=='bf16'and device.type=='cuda'else torch.float32;print(f"ckpt step={blob.get("step")} cfg dim={cfg.dim} hidden={cfg.hidden_dim} depth={cfg.depth} attn={cfg.attn_layers} share_trunk={cfg.share_trunk}");from model.encoder import build_backbone as N;D=None
	if cfg.share_trunk:
		D=N(cfg.backbone,cfg.dim,cfg.heads,cfg.core_depth,cfg.mlp_ratio,cfg.core_attn_layers,grad_checkpoint=False,ssm_selective=cfg.ssm_selective,ssm_delta_min=cfg.ssm_delta_min,ssm_delta_max=cfg.ssm_delta_max,ssm_spec_gamma=cfg.ssm_spec_gamma);O=subset_state(sd,'shared_online');G,H=D.load_state_dict(O,strict=False);print(f"shared core load: missing={len(G)} unexpected={len(H)}")
		if G:print('  missing sample:',G[:8])
		if H:print('  unexpected sample:',H[:8])
	E=ImageEncoder(cfg.image_size,cfg.patch_size,cfg.image_channels,cfg.dim,cfg.heads,cfg.depth,cfg.mlp_ratio,hidden_dim=cfg.hidden_dim,backbone=cfg.backbone,attn_layers=cfg.attn_layers,image_frontend=cfg.image_frontend,frontend_depth=cfg.frontend_depth,core_depth=cfg.core_depth,core_attn_layers=cfg.core_attn_layers,siglip2_model=cfg.siglip2_model,freeze_vision=True,grad_checkpoint=False,shared_encoder=D if cfg.share_trunk else None,ssm_selective=cfg.ssm_selective,ssm_delta_min=cfg.ssm_delta_min,ssm_delta_max=cfg.ssm_delta_max,ssm_spec_gamma=cfg.ssm_spec_gamma);F=TextEncoder(blob['vocab_size'],cfg.text_len,cfg.dim,cfg.heads,cfg.depth,cfg.mlp_ratio,hidden_dim=cfg.hidden_dim,backbone=cfg.backbone,attn_layers=cfg.attn_layers,frontend_depth=cfg.frontend_depth,core_depth=cfg.core_depth,core_attn_layers=cfg.core_attn_layers,embed_factor=cfg.embed_factor,grad_checkpoint=False,text_frontend=cfg.text_frontend,siglip2_text_model=cfg.siglip2_text_model,freeze_text_tower=True,shared_encoder=D if cfg.share_trunk else None,ssm_selective=cfg.ssm_selective,ssm_delta_min=cfg.ssm_delta_min,ssm_delta_max=cfg.ssm_delta_max,ssm_spec_gamma=cfg.ssm_spec_gamma)
	if not cfg.share_trunk:B,I=E.core.load_state_dict(subset_state(sd,'image_online.core'),strict=False);C,J=F.core.load_state_dict(subset_state(sd,'text_online.core'),strict=False);print(f"separate trunk load: img missing={len(B)} unexpected={len(I)}; txt missing={len(C)} unexpected={len(J)}")
	P={k:v for(k,v)in subset_state(sd,'image_online').items()if not k.startswith('core.')};Q={k:v for(k,v)in subset_state(sd,'text_online').items()if not k.startswith('core.')};B,I=E.load_state_dict(P,strict=False);C,J=F.load_state_dict(Q,strict=False);B=[k for k in B if not k.startswith('core.')];C=[k for k in C if not k.startswith('core.')];print(f"image thin-interface load: missing={len(B)} unexpected={len(I)}; text: missing={len(C)} unexpected={len(J)}")
	if B:print('  image missing sample:',B[:8])
	if C:print('  text missing sample:',C[:8])
	E.to(device=device,dtype=dtype).eval();F.to(device=device,dtype=dtype).eval()
	if args.synthetic or not args.manifest:g=torch.Generator().manual_seed(args.seed);imgs=[torch.rand(3,cfg.image_size,cfg.image_size,generator=g)for A in range(args.samples)];pad_id=0;ids=[torch.randint(1,blob['vocab_size'],(cfg.text_len,),generator=g)for A in range(args.samples)];K=[torch.stack(imgs[i:i+args.batch_size]).to(device,dtype=dtype)for i in range(0,args.samples,args.batch_size)];L=[(torch.stack(ids[i:i+args.batch_size]).to(device),pad_id)for i in range(0,args.samples,args.batch_size)]
	else:
		tok=restore_tok(blob)
		if tok is None:raise SystemExit('checkpoint 缺少可恢复的 tokenizer_meta，无法读取真实文本')
		manifest=json.load(open(args.manifest));R=mixture_iterator(manifest['train'],tok,tok.pad_id,cfg.text_len,cfg.image_size,seed=args.seed,shuffle_buffer=200);S=real_batch_fn(R,args.batch_size,device);K,L=[],[];T=math.ceil(args.samples/args.batch_size)
		for V in range(T):U,ids=S();K.append(U.to(dtype=dtype));L.append((ids,tok.pad_id))
	W=run_modality('image',E,K,device);X=run_modality('text',F,L,device);print('\n[done]')
if __name__=='__main__':main()