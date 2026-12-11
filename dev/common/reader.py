'Reader-only counterfactual helpers shared by diagnostic probes.';import math;from contextlib import contextmanager;import torch
@contextmanager
def scale_reader_query_residual(reader,scale=1.):
	if not math.isfinite(float(scale)):raise ValueError('query residual scale 必须为有限数')
	if float(scale)==1.:yield reader;return
	state={}
	def C(_module,args,kwargs):
		if args:state['q']=args[0]
		elif'q'in kwargs:state['q']=kwargs['q']
		else:raise RuntimeError('reader forward 缺少 q 参数')
	def D(_module,_inputs,output):state['q']=output
	def E(_module,_inputs,output):
		if'q'not in state:raise RuntimeError('norm1 执行前未捕获 reader query')
		q=state['q'];return output+(float(scale)-1.)*q.to(output.dtype)
	A=[reader.register_forward_pre_hook(C,with_kwargs=True),reader.norm1.register_forward_hook(E)];B=getattr(reader,'q_adapter',None)
	if B is not None:A.append(B.register_forward_hook(D))
	try:yield reader
	finally:
		for F in A:F.remove()
def transform_attention_target_positions(h,target_valid,mode,shift=1):
	if mode not in('none','mean','shift'):raise ValueError(f"unsupported attention position mode: {mode}")
	if mode=='none':return h
	if h.ndim!=3 or target_valid.shape!=h.shape[:2]:raise ValueError('expected h[B,L,d] and target_valid[B,L]')
	if not target_valid.any():return h
	out=h.clone()
	for b in range(h.size(0)):
		A=target_valid[b].nonzero(as_tuple=False).flatten()
		if A.numel()==0:continue
		rows=h[b,A]
		if mode=='mean':B=rows.mean(dim=0,keepdim=True).expand_as(rows)
		else:
			if A.numel()<2:continue
			C=int(shift)%A.numel();B=torch.roll(rows,shifts=C,dims=0)
		out[b,A]=B.to(out.dtype)
	return out
@contextmanager
def attention_target_position_transform(reader,target_valid,mode,shift=1):
	if mode=='none':yield reader;return
	A=reader._attend
	def B(*args,**kwargs):h=A(*args,**kwargs);return transform_attention_target_positions(h,target_valid,mode=mode,shift=shift)
	reader._attend=B
	try:yield reader
	finally:reader._attend=A