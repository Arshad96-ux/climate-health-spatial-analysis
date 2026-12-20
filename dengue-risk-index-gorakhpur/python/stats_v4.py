import numpy as np, pickle, json
from scipy import stats, optimize
blk=np.load('../blk.npy'); names,R=pickle.load(open('../blkinfo.pkl','rb')); T6,res=pickle.load(open('../table6_v3.pkl','rb'))
cases=np.array([r['Dengue__ca'] for r in R]); pop=np.array([r['Population'] for r in R]); cases=np.array([json.load(open('../cases2025.json'))[n] for n in names]); inc_cen=np.where(pop>0,cases/np.where(pop>0,pop,1)*1e5,0)
WPd=pickle.load(open('../worldpop.pkl','rb')); wp=WPd['wp']; inc_wp=cases/wp*1e5
inc=inc_cen
# ---- queen contiguity from block raster ----
W=np.zeros((20,20))
for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
    a=blk[max(0,-dy):blk.shape[0]-max(0,dy), max(0,-dx):blk.shape[1]-max(0,dx)]
    b=blk[max(0,dy):, max(0,dx):][:a.shape[0],:a.shape[1]]
    m=(a>0)&(b>0)&(a!=b); pr=np.unique(np.c_[a[m],b[m]],axis=0)
    for i,j in pr: W[i-1,j-1]=W[j-1,i-1]=1
print('neighbours per block',dict(zip(names,W.sum(1).astype(int))))
from scipy import ndimage
Wt=np.zeros((20,20))   # queen with 60 m snapping tolerance (digitising slivers)
for i in range(20):
    d=ndimage.binary_dilation(blk==i+1,iterations=2); nb=np.unique(blk[d]); 
    for j in nb:
        if j>0 and j!=i+1: Wt[i,j-1]=Wt[j-1,i]=1
print('tolerant-queen neighbours',dict(zip(names,Wt.sum(1).astype(int))))
cent=np.array([np.argwhere(blk==i+1).mean(0) for i in range(20)])
def knn(ix,k=4):
    c=cent[ix]; d=np.sqrt(((c[:,None]-c[None])**2).sum(-1)); np.fill_diagonal(d,np.inf); Wk=np.zeros_like(d)
    for i in range(len(ix)): Wk[i,np.argsort(d[i])[:k]]=1
    return Wk
def rowstd(Wk):
    s=Wk.sum(1,keepdims=True); return np.divide(Wk,s,out=np.zeros_like(Wk),where=s>0)
W=Wt
Wr=rowstd(W)
rng=np.random.default_rng(7)
def moran(z,Wr,perm=9999):
    z=z-z.mean(); n=len(z); I=n/Wr.sum()*(z@Wr@z)/(z@z)
    sims=np.array([ (lambda p:(p@Wr@p))(rng.permutation(z)) for _ in range(perm)])*n/Wr.sum()/(z@z)
    p=(np.sum(np.abs(sims-sims.mean())>=abs(I-sims.mean()))+1)/(perm+1)
    return I,-1/(n-1),p
def ols(x,y):
    X=np.c_[np.ones(len(x)),x]; b=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@b; return X,b,e
def lm_tests(X,y,e,Wr):
    n=len(y); s2=e@e/n; T=np.trace(Wr.T@Wr+Wr@Wr)
    lme=(e@Wr@e/s2)**2/T
    b=np.linalg.lstsq(X,y,rcond=None)[0]; WXb=Wr@X@b; M=np.eye(n)-X@np.linalg.inv(X.T@X)@X.T
    lml=(e@Wr@y/s2)**2/((WXb@M@WXb)/s2+T)
    return lme,1-stats.chi2.cdf(lme,1),lml,1-stats.chi2.cdf(lml,1)
def poisson_nb(x,cases,pop):
    X=np.c_[np.ones(len(x)),x]; off=np.log(pop)
    def nll_p(b): mu=np.exp(X@b+off); return -np.sum(stats.poisson.logpmf(cases,mu))
    bp=optimize.minimize(nll_p,[np.log(cases.sum()/pop.sum()),0],method='Nelder-Mead',options={'xatol':1e-10,'fatol':1e-10,'maxiter':20000}).x
    mu=np.exp(X@bp+off); disp=np.sum((cases-mu)**2/mu)/(len(x)-2)
    def nll_nb(t):
        b=t[:2]; a=np.exp(t[2]); mu=np.exp(X@b+off); r=1/a
        return -np.sum(stats.nbinom.logpmf(cases,r,r/(r+mu)))
    o=optimize.minimize(nll_nb,[*bp,np.log(0.5)],method='Nelder-Mead',options={'xatol':1e-10,'fatol':1e-10,'maxiter':40000})
    # SE via numerical Hessian
    from numpy.linalg import inv
    def hess(f,t,h=1e-4):
        k=len(t); H=np.zeros((k,k))
        for i in range(k):
            for j in range(k):
                ei=np.eye(k)[i]*h; ej=np.eye(k)[j]*h
                H[i,j]=(f(t+ei+ej)-f(t+ei-ej)-f(t-ei+ej)+f(t-ei-ej))/(4*h*h)
        return H
    se=np.sqrt(np.diag(inv(hess(nll_nb,o.x))))
    z=o.x[1]/se[1]; return dict(poisson_disp=disp,nb_beta=o.x[1],nb_se=se[1],nb_p=2*(1-stats.norm.cdf(abs(z))),nb_alpha=np.exp(o.x[2]),IRR_per_0p1=np.exp(0.1*o.x[1]),IRR_lo=np.exp(0.1*(o.x[1]-1.96*se[1])),IRR_hi=np.exp(0.1*(o.x[1]+1.96*se[1])))
def full(x,y,lab,cases_=None,pop_=None):
    n=len(x); r,p=stats.pearsonr(x,y); rho,ps=stats.spearmanr(x,y); X,b,e=ols(x,y); yh=X@b
    R2=1-e@e/np.sum((y-y.mean())**2); rmse=np.sqrt(np.mean(e**2)); mae=np.mean(np.abs(e))
    H=X@np.linalg.inv(X.T@X)@X.T; h=np.diag(H); s2=e@e/(n-2); cook=e**2/(2*s2)*h/(1-h)**2
    bp=n*(1-np.sum((e**2-(ols(x,e**2)[2]+0)).__pow__(2))/1)  # placeholder
    X2,b2,e2=ols(x,e**2); R2bp=1-e2@e2/np.sum((e**2-np.mean(e**2))**2); BP=n*R2bp; pBP=1-stats.chi2.cdf(BP,1)
    sw_y=stats.shapiro(y); sw_e=stats.shapiro(e)
    bs=[]; 
    for _ in range(10000):
        i=rng.integers(0,n,n)
        if np.std(x[i])>0 and np.std(y[i])>0: bs.append(np.corrcoef(x[i],y[i])[0,1])
    ci=np.percentile(bs,[2.5,97.5])
    loo={names_i: stats.pearsonr(np.delete(x,k),np.delete(y,k))[0] for k,names_i in enumerate(lab['names'])}
    out=dict(n=n,r=r,p=p,rho=rho,p_rho=ps,tau=stats.kendalltau(x,y)[0],b0=b[0],b1=b[1],R2=R2,RMSE=rmse,MAE=mae,
             SW_y=(sw_y[0],sw_y[1]),SW_e=(sw_e[0],sw_e[1]),BP=(BP,pBP),boot_r_CI=tuple(ci),
             cook_max=(lab['names'][int(np.argmax(cook))],float(cook.max())),loo_min=min(loo.items(),key=lambda t:t[1]),loo_max=max(loo.items(),key=lambda t:t[1]),
             yhat=yh,resid=e,cook=cook)
    return out
def show(tag,o):
    print(f"\n== {tag}: n={o['n']} r={o['r']:.3f} (p={o['p']:.3f}, boot95%CI {o['boot_r_CI'][0]:.2f} to {o['boot_r_CI'][1]:.2f}) rho={o['rho']:.3f} (p={o['p_rho']:.3f}) tau={o['tau']:.3f}")
    print(f"   OLS: inc = {o['b0']:.3f} + {o['b1']:.3f}*DRI  R2={o['R2']:.3f} RMSE={o['RMSE']:.3f} MAE={o['MAE']:.3f}")
    print(f"   Shapiro y W={o['SW_y'][0]:.3f} p={o['SW_y'][1]:.4f}; resid W={o['SW_e'][0]:.3f} p={o['SW_e'][1]:.4f}; BP={o['BP'][0]:.2f} p={o['BP'][1]:.3f}")
    print(f"   max Cook {o['cook_max']}; LOO r range {o['loo_min']} .. {o['loo_max']}")
ALL={}
x=T6['DRI']; allidx=np.arange(20); bh=names.index('Bharohiya'); ch=names.index('Chargawan')
sets={'WP_all20':(allidx,inc_wp,wp),'WP_excl_Chargawan(n19)':(np.delete(allidx,ch),inc_wp,wp),'WP_excl_Bharohiya(n19)':(np.delete(allidx,bh),inc_wp,wp),
      'CEN_excl_Bharohiya(n19)':(np.delete(allidx,bh),inc_cen,pop),'CEN_excl_Bharohiya_Chargawan(n18)':(np.delete(allidx,[bh,ch]),inc_cen,pop)}
for tag,(ix,y,den) in sets.items():
    o=full(x[ix],y[ix],{'names':[names[i] for i in ix]}); show(tag,o)
    o['nb']=poisson_nb(x[ix],cases[ix],den[ix]); print('   count model:',{k:round(float(v),4) for k,v in o['nb'].items()}); ALL[tag]=o
print('\n== Global Moran I')
for wname in ['queen','knn4']:
  for lab_,z,ix in [('DRI',x,allidx),('Incidence WorldPop (20)',inc_wp,allidx),('Incidence Census (19)',inc_cen,sets['CEN_excl_Bharohiya(n19)'][0]),('ESI',T6['ESI'],allidx),('VI',T6['VI'],allidx),('HI',T6['HI'],allidx)]:
    Wk=rowstd(W[np.ix_(ix,ix)] if wname=='queen' else knn(ix)); I,EI,p=moran(z[ix],Wk); print(f'  [{wname}] {lab_}: I={I:.3f} E[I]={EI:.3f} p={p:.4f}'); ALL[f'moran_{wname}_'+lab_]=(I,EI,p)
  for tag,(ix,y,den) in sets.items():
    Wk=rowstd(W[np.ix_(ix,ix)] if wname=='queen' else knn(ix))
    X,b,e=ols(x[ix],y[ix]); I,EI,p=moran(e,Wk); lme,pe,lml,pl=lm_tests(X,y[ix],e,Wk)
    print(f'  [{wname}] OLS residuals {tag}: Moran I={I:.3f} p={p:.4f}; LM-error={lme:.3f} p={pe:.3f}; LM-lag={lml:.3f} p={pl:.3f}'); ALL[f'resid_{wname}_'+tag]=(I,p,lme,pe,lml,pl)
pickle.dump((ALL,W,sets),open('../stats_v4.pkl','wb'))
