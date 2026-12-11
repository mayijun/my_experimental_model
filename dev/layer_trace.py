'Opt-in forward RMS trace for encoder blocks (generic checkpoint/model runtime).\n\nNot imported by production. Install with ``install_layer_trace(model, path, steps)``;\nhooks only detach scalar statistics and never modify outputs. Intended for short\nremote diagnostics where a specific optimizer step must be localized.\n';import json;from pathlib import Path;import torch
def install_layer_trace(model,path,steps):
	raw=model.module if hasattr(model,'module')else model;C={int(s)for s in steps};A=[];B=[]
	def F(name):
		def B(_module,_inputs,output):
			if not A or A[-1].get('step')not in C:return
			B=output[0]if isinstance(output,tuple)else output
			if not hasattr(B,'detach')or B.ndim!=3:return
			with torch.no_grad():x=B.detach().float();E=float(x.square().mean().sqrt());F=float(x.abs().max())
			D=A[-1].setdefault('layers',{}).setdefault(name,[]);D.append({'call':len(D),'rms':E,'absmax':F})
		return B
	for modality in('image_online','text_online'):
		enc=getattr(raw,modality,None)
		if enc is None:continue
		for D in('frontend','core'):
			G=getattr(enc,D,None);E=getattr(G,'blocks',None)
			if E is None:continue
			for(i,H)in enumerate(E):name=f"{modality}.{D}.blocks.{i}";B.append(H.register_forward_hook(F(name)))
	class I:
		def begin_step(self,step):
			if int(step)in C:A.append({'step':int(step),'layers':{}})
		def end_step(self,step):
			if A and A[-1].get('step')==int(step):
				with Path(path).open('a',encoding='utf-8')as B:B.write(json.dumps(A[-1],ensure_ascii=False)+'\n')
		def close(self):
			for h in B:h.remove()
	return I()