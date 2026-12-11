'共享统计/几何原语（dev 只读诊断复用）。\n\n``covariance_spectrum`` 与原各脚本内联定义逐字一致，提取目的是消除跨文件\n重复且行为不变。纯 torch 依赖，不 import model/training，便于在任何 dev\n脚本中引用。新增 excitation/transmission 函数只做有限样本描述统计，不把\n统计零集解释成训练收敛保证。\n';import math,torch
def covariance_spectrum(C,n,*,psd_rtol=1e-06):
	'总体 Gram ``C/n`` 的只读 PR/top1/rank99 与 PSD 数值审计。\n\n    返回 ``pr_over_d``、``top1_energy``、``rank99``、最小特征值和负谱计数。\n    PR 使用 Frobenius 平方，与训练 ``covariance_rank_diagnostics`` 同口径；\n    rank99 使用 clamp 后的非负谱能量。零迹/非有限谱返回 valid=False，不把\n    零迹时的 PR=0 当成健康。``n`` 可以是 EMA 的分数计数；调用方负责说明\n    它不是独立样本数，也不据此声明有限样本秩界。\n    ';I=float(n);d=int(C.size(0));B=C.detach().double()/max(I,1.);B=.5*(B+B.t());A=torch.linalg.eigvalsh(B);D=float(B.diagonal().sum());E=float(B.square().sum());J=bool(torch.isfinite(A).all());F=torch.finfo(B.dtype).tiny
	if not J or D<=F or E<=F:return{'valid':False,'d':d,'pr_over_d':None,'top1_energy':None,'rank99':None,'min_eigenvalue':None,'negative_eigenvalues':None,'psd_negative_count':None,'total_trace':D,'frobenius_sq':E}
	G=A.clamp_min(.0).flip(0);K=int((G.cumsum(0)<.99*D).sum().item()+1);H=max(float(A.abs().max()),F);scale=max(1.,H);L=int((A<.0).sum().item());M=int((A<-psd_rtol*scale).sum().item());N=float((-A.clamp_max(.0)).sum());return{'valid':True,'d':d,'pr_over_d':D*D/E/d,'top1_energy':float(G[0]/D),'rank99':min(K,d),'min_eigenvalue':float(A[0]),'min_eigenvalue_over_spectral_scale':float(A[0]/H),'negative_eigenvalues':L,'psd_negative_count_above_tolerance':M,'negative_mass_over_abs_spectral_mass':N/float(A.abs().sum().clamp_min(F)),'psd_tolerance':psd_rtol*scale,'total_trace':D,'frobenius_sq':E}
def excitation_score(rows,*,gamma=9.,energy_floor=1e-12):
	'SADL-style normalized log-det excitation for an ``[N,d]`` matrix.\n\n    The uncentered energy denominator retains a dominant common mean, unlike\n    a centered-only effective-rank score.  ``N <= 1`` and zero/non-finite energy\n    are INVALID, not healthy zero scores.  A nonzero constant matrix is valid\n    and has score zero.\n    ';x=rows.detach().double();n,d=x.shape
	if n<=1 or d<1:return{'valid':False,'reason':'N_LE_1_OR_EMPTY','n':n,'d':d}
	if not bool(torch.isfinite(x).all()):return{'valid':False,'reason':'NON_FINITE','n':n,'d':d}
	C=x.mean(dim=0);D=x-C;B=D.t()@D/n;A=max(float(x.square().mean()),float(energy_floor));m=min(d,n-1)
	if m<1 or A<=energy_floor:return{'valid':False,'reason':'ZERO_ENERGY','n':n,'d':d}
	F=torch.linalg.eigvalsh(.5*(B+B.t())).clamp_min(.0);G=float(torch.log1p(gamma*F/A).sum());H=m*math.log1p(gamma*d/m);E=float(B.trace());return{'valid':True,'n':n,'d':d,'rank_cap':m,'score':G/H,'sample_energy_fraction':E/(d*A),'mean_norm_sq_over_energy':float(C.square().mean())/A,'centered_trace_per_dim':E/d,'uncentered_energy_per_dim':A,'gamma':gamma}
def representation_geometry(rows,*,gamma=9.):
	x=rows.detach().double();B=excitation_score(x,gamma=gamma);n,d=x.shape
	if n<=1 or not B.get('valid'):return B
	C=x-x.mean(dim=0);A=covariance_spectrum(C.t()@C,n);out=dict(B);out.update({'participation_ratio':A['pr_over_d']*d if A.get('pr_over_d')is not None else None,'pr_over_rank_cap':A['pr_over_d']*d/B['rank_cap']if A.get('pr_over_d')is not None else None,'pr_over_d':A['pr_over_d'],'top1_energy':A['top1_energy'],'rank99':A['rank99'],'min_eigenvalue':A['min_eigenvalue'],'negative_eigenvalues':A['negative_eigenvalues']});return out
def _fit_whitening(x,ridge,ridge_eps):
	C=x.mean(dim=0);A=x-C;F,d=x.shape;D=float(A.square().mean())
	if D<=.0:return None
	G=A.t()@A/F;a=G+ridge*max(D/d,ridge_eps)*torch.eye(d,dtype=x.dtype,device=x.device);B,E=torch.linalg.eigh(.5*(a+a.t()));B=B.clamp_min(torch.finfo(B.dtype).tiny);w=E*B.rsqrt().unsqueeze(0)@E.t();return C,A@w,w
def crossfit_transmission(h,z,*,folds=4,seed=1729,ridge=.01,ridge_eps=1e-12,gamma=9.,modes=8,permutations=2):
	'Held-out correlations along CCA directions fitted on training folds.\n\n    For each fold, means, ridge whitening and at most ``modes`` paired\n    canonical directions are estimated on the other rows.  Those fixed\n    directions are applied to held-out rows, and Pearson correlation of each\n    pair is computed only within the held-out fold.  The normalized score is\n\n      mean_j log(1 + gamma * r_j^2) / log(1 + gamma).\n\n    Permuting held-out z rows gives a within-fold null.  This avoids the\n    near-one in-sample CCA obtained when ``N <= dH+dZ``.  It remains a linear,\n    finite-sample diagnostic: null-level scores do not prove absence of\n    nonlinear information, and it is not a full Jacobian measurement.\n    ';h=h.detach().double();z=z.detach().double()
	if h.shape[0]!=z.shape[0]or h.ndim!=2 or z.ndim!=2:raise ValueError('transmission requires aligned [N,dH] and [N,dZ]')
	n=int(h.shape[0]);G={'folds':folds,'seed':seed,'ridge':ridge,'gamma':gamma,'modes_requested':modes,'n':n,'d_h':int(h.shape[1]),'d_z':int(z.shape[1])}
	if n<2*folds:return{**G,'valid':False,'reason':'N_LT_2_FOLDS'}
	L=torch.Generator(device='cpu').manual_seed(seed);V=torch.randperm(n,generator=L);M=torch.empty(n,dtype=torch.long);M[V]=torch.arange(n,dtype=torch.long)%folds;B=[];C=[];D=[]
	for N in range(folds):
		E=M==N;H=~E;I=int(E.sum());O=_fit_whitening(h[H],ridge,ridge_eps);P=_fit_whitening(z[H],ridge,ridge_eps)
		if O is None or P is None:continue
		W,J,X=O;Y,Z,a=P;b=J.t()@Z/J.shape[0];u,i,c=torch.linalg.svd(b,full_matrices=False);v=c.t();m=min(int(modes),u.shape[1],v.shape[1],J.shape[0]-1,I-1)
		if m<1:continue
		d=X@u[:,:m];e=a@v[:,:m];K=(h[E]-W)@d;Q=(z[E]-Y)@e
		def R(z_projected):A=K-K.mean(dim=0);B=z_projected-z_projected.mean(dim=0);C=(A*B).sum(dim=0);D=(A.square().sum(dim=0)*B.square().sum(dim=0)).sqrt();E=C/D.clamp_min(torch.finfo(K.dtype).tiny);return E.clamp(-1.,1.)
		F=R(Q)
		def S(r_values):return float(torch.log1p(gamma*r_values.square()).mean()/math.log1p(gamma))
		value=S(F);A=[];f=[]
		for j in range(int(permutations)):g=torch.randperm(I,generator=L);T=R(Q[g]);A.append(S(T));f.append(T)
		U=sum(A)/len(A)if A else None;B.append({'fold':N,'n_train':int(H.sum()),'n_test':I,'modes':m,'score':value,'r_squared_mean':float(F.square().mean()),'r':[float(v)for v in F],'permuted_score_mean':U,'permuted_score_max':max(A)if A else None});C.extend(float(v)for v in F)
		if A:D.append(U)
	if not B:return{**G,'valid':False,'reason':'NO_VALID_FOLDS'}
	return{**G,'valid':True,'score':sum(row['score']for row in B)/len(B),'r_squared_mean':sum(A*A for A in C)/len(C),'r_mean_abs':sum(abs(A)for A in C)/len(C),'permuted_score_mean':sum(D)/len(D)if D else None,'folds_detail':B,'scope':'held-out fixed-direction linear canonical correlation; not full Jacobian/nonlinear information'}