'Profile real B=1 loss forward/backward with reversible M-bar observations.\n\nNo optimizer/EMA step and no checkpoint write.  The memory bank is restored after\neach timed call so diagnostic and non-diagnostic runs see the same history.  This\nmeasures microbatch compute, not full optimizer-step wall time or data loading.\n';from __future__ import annotations;import argparse,json,sys;from pathlib import Path;import torch;sys.path.insert(0,str(Path(__file__).resolve().parents[1]));from dev.common.ckpt import build_model,load_blob;from training.losses import forward_losses,maybe_autocast
def snapshot_memory(raw):return{key:{A:value.detach().cpu().clone()if torch.is_tensor(value)else value for(A,value)in A.items()}for(key,A)in raw.memory_bank._entries.items()}
def restore_memory(raw,snapshot):A=raw.memory_bank;A._entries={key:{B:value.to(A._device)if torch.is_tensor(value)else value for(B,value)in B.items()}for(key,B)in snapshot.items()}
def main(argv=None):
	A=argparse.ArgumentParser(description=__doc__);A.add_argument('ckpt');A.add_argument('manifest');A.add_argument('--skip',type=int,default=0);A.add_argument('--seed',type=int,default=42);A.add_argument('--warmup',type=int,default=1);A.add_argument('--repeat',type=int,default=3);A.add_argument('--grad-checkpoint',type=int,choices=[0,1],default=-1,help='override checkpoint GC before model construction; -1 preserves cfg');A.add_argument('--rng-seed',type=int,default=123);A.add_argument('--siglip-pos-cache',choices=['on','off'],default='on',help='toggle frozen SigLIP position-table interpolation cache for A/B timing');A.add_argument('--model-dtype',choices=['fp32','bf16'],default='fp32',help="fp32 matches train.py parameters under autocast; bf16 reproduces C147's explicit model.to(bf16)");A.add_argument('--image-dtype',choices=['fp32','bf16'],default='fp32',help='fp32 matches real_batch_fn; bf16 reproduces the earlier C147 profile input cast');A.add_argument('--profile',action='store_true');A.add_argument('--profile-output',default='/tmp/jepa_train_profile.txt');A.add_argument('--trace-output',default='',help='optional Chrome trace JSON; only written when --profile');A.add_argument('--profile-stack-depth',type=int,default=8,help='Python stack grouping rows; 0 disables stack grouping');A.add_argument('--output',required=True);args=A.parse_args(argv)
	if not torch.cuda.is_available():raise SystemExit('CUDA required')
	device=torch.device('cuda');blob=load_blob(args.ckpt)
	if args.grad_checkpoint>=0:
		G=bool(args.grad_checkpoint)
		if isinstance(blob['cfg'],dict):blob['cfg']['grad_checkpoint']=G
		else:setattr(blob['cfg'],'grad_checkpoint',G)
	cfg,tok,model=build_model(blob,device,eval_mode=True);model.train();N=torch.bfloat16 if args.model_dtype=='bf16'else torch.float32;O=torch.bfloat16 if args.image_dtype=='bf16'else torch.float32;model.to(dtype=N);raw=model;H=[]
	for module in model.modules():
		B=getattr(module,'vision_model',None);B=getattr(B,'embeddings',None)
		if B is not None and hasattr(B,'_jepa_pos_cache_enabled'):B._jepa_pos_cache_enabled=args.siglip_pos_cache=='on';H.append(B)
	manifest=json.loads(Path(args.manifest).read_text());from data_prepare.hf_datasets import mixture_iterator as P;D=P(manifest['train'],tok,tok.pad_id,cfg.text_len,cfg.image_size,seed=args.seed,shuffle_buffer=0,include_source=True,augment=False)
	for W in range(args.skip):next(D)
	item=next(D);E,ids=item[0],item[1];Q=getattr(D,'last_regions',None);E=E.unsqueeze(0).to(device,dtype=O);ids=torch.as_tensor(ids).unsqueeze(0).to(device)
	if getattr(raw.sequence_mean_memory,'capacity',0):raise SystemExit('profiler currently requires sequence FIFO capacity=0')
	R=snapshot_memory(raw)
	def I(diagnostics):
		restore_memory(raw,R);raw._reset_ac_buffer();model.zero_grad(set_to_none=True);torch.manual_seed(args.rng_seed);torch.cuda.manual_seed_all(args.rng_seed);A=torch.cuda.Event(enable_timing=True);B=torch.cuda.Event(enable_timing=True);torch.cuda.synchronize();A.record()
		with torch.random.fork_rng(devices=[device]):
			torch.manual_seed(args.rng_seed);torch.cuda.manual_seed_all(args.rng_seed)
			with maybe_autocast(device):C,D,F=forward_losses(model,E,ids,tok.pad_id,tok.mask_id,step=100,total_steps=100,diagnostics=diagnostics,return_contrib=False,region_meta=Q)
			C.backward()
		B.record();torch.cuda.synchronize();return float(A.elapsed_time(B)),float(C.detach())
	F={'ckpt':args.ckpt,'protocol':'B=1 fwd+bwd, no optimizer/EMA; CUDA autocast bf16','model_dtype':args.model_dtype,'image_dtype':args.image_dtype,'siglip_pos_cache':args.siglip_pos_cache,'siglip_pos_cache_modules':len(H),'runs':{}}
	for diagnostics in(False,True):
		torch.cuda.reset_peak_memory_stats();C=[];J=[]
		for i in range(args.warmup+args.repeat):
			S,T=I(diagnostics)
			if i>=args.warmup:C.append(S);J.append(T)
		key='diagnostics'if diagnostics else'no_diagnostics';F['runs'][key]={'times_ms':C,'losses':J,'median_ms':sorted(C)[len(C)//2],'peak_memory_gb':torch.cuda.max_memory_allocated()/1e9};print(key,F['runs'][key],flush=True)
	if args.profile:
		U=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]
		with torch.profiler.profile(activities=U,record_shapes=True,with_stack=args.profile_stack_depth>0)as K:I(True)
		L=K.key_averages(group_by_stack_n=max(args.profile_stack_depth,0));M=L.table(sort_by='self_cuda_time_total',row_limit=35);Path(args.profile_output).write_text(M);V=L.table(sort_by='self_cpu_time_total',row_limit=60);Path(args.profile_output+'.cpu.txt').write_text(V)
		if args.trace_output:K.export_chrome_trace(args.trace_output)
		print(M)
	Path(args.output).write_text(json.dumps(F,indent=2)+'\n')
if __name__=='__main__':main()