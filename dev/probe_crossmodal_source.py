'配对测量图像 source 对文本条件 CE 的边际影响（通用只读诊断）。\n\n用法：\n  python dev/probe_crossmodal_source.py CKPT MANIFEST --samples 16 --output out.json\n\n对同一文本上下文与确定性 mask，比较 own / other / zero-attention：\n- other：另一条样本的图像 source；\n- zero-attention：仅把 reader 的 _attend 输出置零，保留 query 残差与 MLP。\nCE 用 fp32 logits 计算，避免 bf16 把微小差异量化为 0。\n\n边界：这不是检索、配对准确率或语义对齐证明；只覆盖指定 checkpoint、\n数据采样、mask 和样本数。不修改权重，不保存梯度或优化器状态。\n';import argparse,hashlib,json,statistics,sys;from pathlib import Path;from unittest import mock;import torch,torch.nn.functional as F;sys.path.insert(0,str(Path(__file__).resolve().parents[1]));from data_prepare.hf_datasets import mixture_iterator;from inference.run import load_checkpoint;from training.losses import text_reconstruction_loss;from dev.common.ckpt import text_content_mask;from dev.common.reader import scale_reader_query_residual


def apply_query_mask(ids, content_mask, pad_id, mask_id, mode, loss_mask=None):
    """Apply the requested query protocol without changing target positions."""
    if mode not in ('content', 'all_valid', 'none'):
        raise ValueError(f'unknown query mask: {mode}')
    masked = ids.clone()
    if loss_mask is not None:
        masked[loss_mask] = mask_id
    if mode == 'content':
        masked[content_mask] = mask_id
    elif mode == 'all_valid':
        masked[ids != pad_id] = mask_id
    return masked


def fixed_eval_row(skip, index):
    """Fixed-eval rows advance by one per requested sample, not two."""
    if skip < 0 or index < 0:
        raise ValueError('skip and index must be non-negative')
    return int(skip + index)


def donor_target_cells(own_ids, donor_ids, donor_content, target_mask):
    """Same-position donor token indices for each valid own target cell.

    Returns ``positions`` [K,L], ``token_ids`` [K,L] (-1 invalid), and
    ``valid`` [K,L].  Batch size is currently one for the source probe.
    """
    if own_ids.shape != donor_ids.shape or own_ids.shape != target_mask.shape:
        raise ValueError('own/donor ids and target mask must have the same shape')
    if own_ids.ndim != 2:
        raise ValueError('expected [B,L] token ids')
    valid = target_mask.clone()
    valid &= donor_content
    valid &= donor_ids >= 0
    token_ids = donor_ids.masked_fill(~valid, -1)
    positions = torch.arange(own_ids.size(1)).view(1, -1).expand_as(own_ids)
    return positions, token_ids, valid


def main(argv=None):
	p=argparse.ArgumentParser(description=__doc__);p.add_argument('ckpt');p.add_argument('manifest',nargs='?');p.add_argument('--eval-pt',default=None,help='可选 dev/export_eval_set.py 固定评测集；此时 skip/samples 按全局行号索引，other 取当前顺序下一条');p.add_argument('--samples',type=int,default=16);p.add_argument('--all-mask-query',action='store_true',help='等价于 --query-mask all_valid（保留旧调用）');p.add_argument('--query-mask',choices=('content','all_valid','none'),default=None,help='content=只遮蔽非特殊内容 token（C224 协议）；all_valid=遮蔽所有非 pad；none=不额外遮蔽。默认由 --all-mask-query 推导');p.add_argument('--all-valid-targets',action='store_true',help='CE 评估全部有效文本位置，而非固定奇数内容位置');p.add_argument('--token-breakdown',action='store_true',help='额外按非特殊内容词/特殊token汇总逐位置CE；只影响诊断输出');p.add_argument('--token-records',action='store_true',help='保存每个目标位置的own/other/zero CE、位置、token id与内容标记；需同时--token-breakdown');p.add_argument('--donor-token-contrast',action='store_true',help='在相同 own 目标位置额外聚集 other caption token logit，用于 donor lexical shift；只适用于 image source + content/all_valid query');p.add_argument('--attention-gains',type=float,nargs='+',default=[],help='只读缩放 _attend 原始输出；会被后续 LayerNorm 基本抵消，用于验证尺度不变性');p.add_argument('--residual-gains',type=float,nargs='+',default=[],help='只读缩放 norm1(_attend) 后的残差分支；1=原始，作用在 q+gain*norm1(h)');p.add_argument('--query-residual-scale',type=float,default=1.,help='诊断缩放 reader 残差 q：g 时 x=g*q+norm1(h)；0 不移除注意力 Q，只移除残差 q');p.add_argument('--direct-text-baseline',action='store_true',help='额外把干净 online 文本 Z 直接送入 text_decoder（绕过 reader/query）');p.add_argument('--decoder-valid',action='store_true',help='C47：own/other/zero 文本 decoder 接收目标 valid；默认保持历史 no-valid 训练路径');p.add_argument('--decoder-fp32',action='store_true',help='仅将text_decoder权重/输入转fp32；编码器/reader仍bf16，用于评分精度审计');p.add_argument('--source-kind',choices=['image','text'],default='image',help='image=正常图像源；text=干净文本 Z 的 oracle 通路上限，不是可训练跨模态方案');p.add_argument('--seed',type=int,default=123);p.add_argument('--skip',type=int,default=0,help='按固定数据流顺序先跳过的样本数；用于不同 eval 窗口');p.add_argument('--shuffle-buffer',type=int,default=0);p.add_argument('--split',choices=['eval','train'],default='eval',help='eval=manifest eval（默认）；train=manifest train（训练分布探针，不等于已记忆样本）');p.add_argument('--output',required=True);args=p.parse_args(argv)
	if args.token_records and not args.token_breakdown:p.error('--token-records requires --token-breakdown')
	if args.query_mask is None:args.query_mask='all_valid' if args.all_mask_query else 'none'
	if args.all_mask_query and args.query_mask!='all_valid':p.error('--all-mask-query conflicts with --query-mask '+args.query_mask)
	if args.donor_token_contrast and (args.source_kind!='image' or args.query_mask=='none'):
		p.error('--donor-token-contrast requires image source and an explicit masked query')
	if not torch.cuda.is_available():raise SystemExit('该探针需要 CUDA（checkpoint 按 bf16 加载）')
	device=torch.device('cuda');model,cfg,tokenizer=load_checkpoint(args.ckpt,device);model.eval()
	if args.decoder_fp32 or args.donor_token_contrast:model.text_decoder.float()
	pad_id,k=tokenizer.pad_id,tokenizer.mask_id
	eval_meta=None;eval_sha=None
	if args.eval_pt:
		if args.shuffle_buffer not in (0,None):p.error('--eval-pt 不支持 shuffle_buffer')
		from dev.common.eval_set import load_fixed_eval
		images,text_ids,captions,eval_meta=load_fixed_eval(args.eval_pt)
		eval_sha=hashlib.sha256(Path(args.eval_pt).read_bytes()).hexdigest()
		def fixed_at(index):
			if index>=images.size(0):raise IndexError(f'固定 eval 行号 {index} 超出 {images.size(0)}')
			return images[index].float().div(255.),text_ids[index].clone(),'__fixed_eval__'
		args.manifest=str(eval_meta.get('manifest') or '')
	else:
		if not args.manifest:p.error('需要 MANIFEST 或 --eval-pt')
		manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
		if args.split not in manifest or not manifest[args.split]:raise SystemExit(f"manifest 缺少非空 split={args.split!r}")
		a=mixture_iterator(manifest[args.split],tokenizer,pad_id,cfg.text_len,cfg.image_size,seed=args.seed,shuffle_buffer=args.shuffle_buffer,include_source=True,augment=False)
		for K in range(args.skip):next(a)
	l=next(model.image_online.parameters()).dtype;C=[];E=[];m={'content':[],'special':[]};o=[];L={f"attend:{g}":[]for g in args.attention_gains};L.update({f"residual:{g}":[]for g in args.residual_gains});r=0
	with torch.no_grad():
		for i in range(args.samples):
			own_stream_index=(fixed_eval_row(args.skip,i) if args.eval_pt
			                  else args.skip+2*i)
			other_stream_index=own_stream_index+1
			if args.eval_pt:R,ids,M=fixed_at(own_stream_index);S,T,s=fixed_at(other_stream_index)
			else:R,ids,M=next(a);S,T,s=next(a)
			R=R.unsqueeze(0).to(device=device,dtype=l);S=S.unsqueeze(0).to(device=device,dtype=l);ids=torch.as_tensor(ids,dtype=torch.long).unsqueeze(0).to(device);T=torch.as_tensor(T,dtype=torch.long).unsqueeze(0).to(device);D=ids!=pad_id;AM=T!=pad_id;H=text_content_mask(ids,tokenizer,pad_id);donor_content=text_content_mask(T,tokenizer,pad_id);q=H.to(torch.long).cumsum(dim=1)-1;B=D if args.all_valid_targets else H&(q[0]%2==1)&(H.sum()>=4)
			if int(B.sum())==0:r+=1;continue
			b=apply_query_mask(ids,H,pad_id,k,args.query_mask,loss_mask=B)
			t,A8=model.image_online(R);I,N=t,A8;O,U=model.image_online(S)
			if args.source_kind=='text':I,N=model.text_online(ids,pad_id=pad_id);O,U=model.text_online(T,pad_id=pad_id)
			V,K=model.text_online(b,pad_id=pad_id)
			def P(image_z,image_valid,zero_attention=False,gain=None,residual_gain=None):
				with scale_reader_query_residual(model.txt_from_img,args.query_residual_scale):
					if zero_attention:
						with mock.patch.object(model.txt_from_img,'_attend',return_value=t.new_zeros(1,D.size(1),cfg.dim)):z=model.txt_from_img(V,image_z,q_valid=D,source_valid=image_valid)
					elif gain is not None and gain!=1.:
						C=model.txt_from_img._attend
						def E(*attend_args,**attend_kwargs):return C(*attend_args,**attend_kwargs)*gain
						with mock.patch.object(model.txt_from_img,'_attend',side_effect=E):z=model.txt_from_img(V,image_z,q_valid=D,source_valid=image_valid)
					elif residual_gain is not None and residual_gain!=1.:
						def G(_module,_inputs,output):return output*residual_gain
						H=model.txt_from_img.norm1.register_forward_hook(G)
						try:z=model.txt_from_img(V,image_z,q_valid=D,source_valid=image_valid)
						finally:H.remove()
					else:z=model.txt_from_img(V,image_z,q_valid=D,source_valid=image_valid)
				J,logits,A=text_reconstruction_loss(model.text_decoder,z,ids,pad_id,source_is_text=False,valid=D if args.decoder_valid else None,loss_valid=B,decoder_input_float=args.decoder_fp32);I=F.cross_entropy(logits.float(),ids[A]);return I,z,logits,int(A.sum())
			Q,u,J,A9=P(I,N);W,AA,c,K=P(O,U);X,AB,d,K=P(I,N,zero_attention=True)
			if args.direct_text_baseline:AC,AD,AE=text_reconstruction_loss(model.text_decoder,model.text_online(ids,pad_id=pad_id)[0],ids,pad_id,source_is_text=True,valid=D,loss_valid=B);E.append({'index':i,'ce':float(AC),'n_ce':int(AE.sum()),'target_logit_mean':float(AD.float().gather(-1,ids[B].unsqueeze(-1)).mean())})
			if args.token_breakdown:
				with torch.no_grad():
					def e(logits):A=F.cross_entropy(logits.float(),ids[B],reduction='none');out=torch.zeros(ids.shape,device=ids.device,dtype=A.dtype);out[B]=A;return out
					v=e(J);w=e(c);x=e(d);AF={'content':B&H,'special':B&~H}
					if args.token_records:
						AG=torch.nonzero(B[0],as_tuple=False).flatten()
						for G in AG.tolist():o.append({'index':i,'position':int(G),'content_position':int(q[0,G]),'token_id':int(ids[0,G]),'is_content':bool(H[0,G]),'valid_length':int(D.sum()),'own_ce':float(v[0,G]),'other_ce':float(w[0,G]),'zero_attention_ce':float(x[0,G])})
					for(f,Y)in AF.items():
						count=int(Y.sum())
						if count:m[f].append({'own_sum':float(v[Y].sum()),'other_sum':float(w[Y].sum()),'zero_sum':float(x[Y].sum()),'count':count})
			Q,W,X=map(lambda x:float(x),(Q,W,X))
			if args.source_kind=='image':y=float((O-I).abs().mean())
			else:
				def z(z,valid):A=valid.to(z.dtype).unsqueeze(-1);return(z*A).sum(dim=1)/A.sum(dim=1).clamp_min(1.)
				y=float((z(O,U)-z(I,N)).abs().mean())
			for A0 in L:AH,value=A0.split(':',1);gain=float(value);kwargs={'gain':gain}if AH=='attend'else{'residual_gain':gain};g_own,AI,A1,K=P(I,N,**kwargs);g_other,AJ,A2,K=P(O,U,**kwargs);L[A0].append({'index':i,'own':float(g_own),'other':float(g_other),'delta_other_minus_own':float(g_other-g_own),'reader_z_absdiff_other_vs_own':float((AJ-AI).abs().mean()),'logits_other_absdiff':float((A2.float()-A1.float()).abs().mean()),'target_logit_other_minus_own':float((A2.float()-A1.float()).gather(-1,ids[B].unsqueeze(-1)).mean())})
			target_logits_own=J.float().gather(-1,ids[B].unsqueeze(-1)).mean()
			target_logits_other=c.float().gather(-1,ids[B].unsqueeze(-1)).mean()
			target_logits_zero=d.float().gather(-1,ids[B].unsqueeze(-1)).mean()
			donor_row=None
			if args.donor_token_contrast:
				_pos,donor_ids,donor_valid=donor_target_cells(
					ids,T,donor_content,B)
				with torch.no_grad():
					def full_logits(reader_z):
						# J/c/d are sparse [K,V] logits at CE positions, not
						# [B,L,V].  Reuse the same decoder protocol for the
						# additional same-position donor vocabulary lookups.
						return model.text_decoder(
							reader_z,
							valid=D if args.decoder_valid else None).float()
					def donor_values(logits):
						values=logits.gather(-1,donor_ids.clamp_min(0).unsqueeze(-1)).squeeze(-1)
						own_values=logits.gather(-1,ids.unsqueeze(-1)).squeeze(-1)
						pred=logits.argmax(dim=-1)
						return values,own_values,pred
					dv_own,ov_own,pred_own=donor_values(full_logits(u))
					dv_other,ov_other,pred_other=donor_values(full_logits(AA))
					dv_zero,ov_zero,pred_zero=donor_values(full_logits(AB))
					cells=[]
					for pos in torch.nonzero(donor_valid[0],as_tuple=False).flatten().tolist():
						donor_token=int(T[0,pos]); own_token=int(ids[0,pos])
						cells.append({
							'position':int(pos),'own_token':own_token,'donor_token':donor_token,
							'same_token':own_token==donor_token,
							'own_token_logit_own_source':float(ov_own[0,pos]),
							'own_token_logit_other_source':float(ov_other[0,pos]),
							'donor_token_logit_own_source':float(dv_own[0,pos]),
							'donor_token_logit_other_source':float(dv_other[0,pos]),
							'donor_token_logit_zero_source':float(dv_zero[0,pos]),
							'donor_minus_own_logit_own_source':float(dv_own[0,pos]-ov_own[0,pos]),
							'donor_minus_own_logit_other_source':float(dv_other[0,pos]-ov_other[0,pos]),
							'argmax_own_source':int(pred_own[0,pos]),
							'argmax_other_source':int(pred_other[0,pos]),
							'other_argmax_is_donor':bool(pred_other[0,pos]==donor_token),
							'own_argmax_is_donor':bool(pred_own[0,pos]==donor_token),
						})
					donor_row={
						'n_valid_cells':len(cells),
						'n_same_token':sum(x['same_token'] for x in cells),
						'n_different_token':sum(not x['same_token'] for x in cells),
						'n_own_target_positions':int(B.sum()),
						'cells':cells,
						'boundary':'same absolute position only; not full donor CE, paraphrase equivalence, source selection accuracy, or semantic alignment',
					}
			C.append({'index':i,'source_index':own_stream_index,'other_source_index':other_stream_index,'source':M,'other_source':s,'same_source_type':M==s,'source_kind':args.source_kind,'n_ce':A9,'n_text':int(D.sum()),'target_logit_own':float(target_logits_own),'target_logit_other':float(target_logits_other),'target_logit_zero':float(target_logits_zero),'donor_token_contrast':donor_row,'image_input_absdiff_other_vs_own':float((S-R).abs().mean())if args.source_kind=='image'else None,'source_z_absdiff_other_vs_own':y,'reader_z_absdiff_other_vs_own':float((AA-u).abs().mean()),'reader_z_absdiff_zeroattn_vs_own':float((AB-u).abs().mean()),'logits_other_absdiff':float((c.float()-J.float()).abs().mean()),'logits_zeroattn_absdiff':float((d.float()-J.float()).abs().mean()),'logits_own_rms':float(J.float().square().mean().sqrt()),'target_logit_other_minus_own':float((c.float()-J.float()).gather(-1,ids[B].unsqueeze(-1)).mean()),'target_logit_zeroattn_minus_own':float((d.float()-J.float()).gather(-1,ids[B].unsqueeze(-1)).mean()),'own':Q,'other':W,'zero_attention':X,'delta_other_minus_own':W-Q,'delta_zeroattn_minus_own':X-Q})
	n=max(len(C),1)
	def A(key):A=[A[key]for A in C if A.get(key)is not None];return sum(A)/len(A)if A else None
	AK=['n_ce','own','other','zero_attention','delta_other_minus_own','delta_zeroattn_minus_own','image_input_absdiff_other_vs_own','source_z_absdiff_other_vs_own','reader_z_absdiff_other_vs_own','reader_z_absdiff_zeroattn_vs_own','logits_other_absdiff','logits_zeroattn_absdiff','logits_own_rms','target_logit_other_minus_own','target_logit_zeroattn_minus_own']
	def g(rows):
		if not rows:return{'n':0}
		return{'n':len(rows),**{f"mean_{k}":sum(A[k]for A in rows if A.get(k)is not None)/max(sum(A.get(k)is not None for A in rows),1)if any(A.get(k)is not None for A in rows)else None for k in AK},'other_worse_count':sum(A['delta_other_minus_own']>0 for A in rows),'zeroattn_worse_count':sum(A['delta_zeroattn_minus_own']>0 for A in rows),'target_logit_other_higher_count':sum(A['target_logit_other_minus_own']>0 for A in rows)}
	Z={}
	for M in sorted({A['source']for A in C}):Z[M]=g([A for A in C if A['source']==M])
	Z['__same_source_type__']=g([A for A in C if A['same_source_type']]);Z['__cross_source_type__']=g([A for A in C if not A['same_source_type']]);A3={}
	for(AL,rows)in L.items():
		if rows:h=[A['delta_other_minus_own']for A in rows];A3[AL]={'n':len(rows),'mean_own_ce':sum(A['own']for A in rows)/len(rows),'mean_other_ce':sum(A['other']for A in rows)/len(rows),'mean_delta_other_minus_own':sum(h)/len(rows),'median_delta_other_minus_own':statistics.median(h),'other_worse_count':sum(x>0 for x in h),'mean_reader_z_absdiff_other_vs_own':sum(A['reader_z_absdiff_other_vs_own']for A in rows)/len(rows),'mean_logits_other_absdiff':sum(A['logits_other_absdiff']for A in rows)/len(rows),'mean_target_logit_other_minus_own':sum(A['target_logit_other_minus_own']for A in rows)/len(rows)}
	A4={}
	for(f,rows)in m.items():
		count=sum(A['count']for A in rows)
		if count:j=sum(A['own_sum']for A in rows);A5=sum(A['other_sum']for A in rows);A6=sum(A['zero_sum']for A in rows);A4[f]={'n_tokens':count,'n_sequences':len(rows),'own_ce':j/count,'other_ce':A5/count,'zero_attention_ce':A6/count,'other_minus_own':(A5-j)/count,'zeroattn_minus_own':(A6-j)/count}
	A7={'ckpt':args.ckpt,'eval_pt':str(args.eval_pt) if args.eval_pt else None,'eval_pt_sha256':eval_sha,'eval_meta':eval_meta,'source_index_semantics':('fixed eval global row = skip + record.index; other = source_index + 1 (last requested row may read skip+samples); ' if args.eval_pt else 'manifest stream source index = skip + 2*record.index; other = source_index + 1; ')+'zero-based global rows','samples_requested':args.samples,'samples_used':len(C),'skipped_no_replaced_tokens':r,'all_mask_query':args.query_mask=='all_valid','query_mask':args.query_mask,'query_residual_scale':float(args.query_residual_scale),'query_residual_semantics':'x=g*q+norm1(_attend); Q/K/V attention unchanged; g=0 does not zero attention Q','all_valid_targets':bool(args.all_valid_targets),'decoder_valid':bool(args.decoder_valid),'decoder_fp32_only':bool(args.decoder_fp32),'source_kind':args.source_kind,'seed':args.seed,'skip':args.skip,'shuffle_buffer':args.shuffle_buffer,'target_rule':'all_valid'if args.all_valid_targets else'non_special_content_odd_index','split':args.split,'split_boundary':'训练分布流；shuffle_buffer=0 且不保证是本 run 实际见过/记住的样本'if args.split=='train'else'未参与本报告训练的 eval 流','mean_n_ce':A('n_ce'),'mean_own_ce':A('own'),'mean_other_ce':A('other'),'mean_zero_attention_ce':A('zero_attention'),'mean_delta_other_minus_own':A('delta_other_minus_own'),'mean_delta_zeroattn_minus_own':A('delta_zeroattn_minus_own'),'other_worse_count':sum(A['delta_other_minus_own']>0 for A in C),'zeroattn_worse_count':sum(A['delta_zeroattn_minus_own']>0 for A in C),'mean_image_input_absdiff_other_vs_own':A('image_input_absdiff_other_vs_own'),'mean_source_z_absdiff_other_vs_own':A('source_z_absdiff_other_vs_own'),'mean_reader_z_absdiff_other_vs_own':A('reader_z_absdiff_other_vs_own'),'mean_reader_z_absdiff_zeroattn_vs_own':A('reader_z_absdiff_zeroattn_vs_own'),'mean_logits_other_absdiff':A('logits_other_absdiff'),'mean_logits_zeroattn_absdiff':A('logits_zeroattn_absdiff'),'mean_logits_own_rms':A('logits_own_rms'),'mean_target_logit_other_minus_own':A('target_logit_other_minus_own'),'mean_target_logit_zeroattn_minus_own':A('target_logit_zeroattn_minus_own'),'target_logit_other_higher_count':sum(A['target_logit_other_minus_own']>0 for A in C),'direct_text_decoder_baseline':{'n':len(E),'mean_ce':sum(A['ce']for A in E)/max(1,len(E)),'mean_target_logit':sum(A['target_logit_mean']for A in E)/max(1,len(E)),'records':E,'boundary':'干净文本Z直接进入text_decoder，绕过reader和masked query；含答案，仅诊断自重建可读性，不是跨模态检索或严格上界。'},'by_source':Z,'token_breakdown':A4,'token_records':o,'attention_gain_summary':A3,'attention_gain_records':L,'boundary':('ORACLE clean-text source, including answer tokens; only an upper-bound pathway diagnostic, never a trainable image alignment result. 'if args.source_kind=='text'else'')+'Only source sensitivity at this checkpoint/sample/mask; not retrieval, pairing accuracy, semantic alignment or convergence.','records':C};Path(args.output).write_text(json.dumps(A7,indent=2),encoding='utf-8');print(json.dumps({k:v for(k,v)in A7.items()if k!='records'},indent=2));return 0
if __name__=='__main__':raise SystemExit(main())