import numpy as np, pickle
from scipy import optimize, stats
exec(open('stats_v4.py').read().split("def moran")[0])   # reuse weights matrices and incidence
T6,res=pickle.load(open('../table6_v3.pkl','rb')); x=T6['DRI']
def fit(y,x,Wk,kind):
    n=len(y); X=np.c_[np.ones(n),x]
    def ll(p,Xm):
        A=np.eye(n)-p*Wk
        if kind=='lag': yy=A@y; XX=Xm
        else: yy=A@y; XX=A@Xm
        b=np.linalg.lstsq(XX,yy,rcond=None)[0]; e=yy-XX@b; s2=e@e/n
        return -n/2*np.log(s2)+np.linalg.slogdet(A)[1], b
    grid=np.linspace(-0.99,0.99,199)
    r=optimize.minimize_scalar(lambda p:-ll(p,X)[0],bounds=(-0.99,0.99),method='bounded').x
    l1,b=ll(r,X); l0=max(ll(p,X[:,:1])[0] for p in grid)
    e0=y-X@np.linalg.lstsq(X,y,rcond=None)[0]; lols=-n/2*np.log(e0@e0/n)
    return dict(param=r,b1=b[1],LR_param_p=1-stats.chi2.cdf(2*(l1-lols),1),LR_beta_p=1-stats.chi2.cdf(2*(l1-l0),1))
for wn,Wk in [('queen',rowstd(W)),('knn4',rowstd(knn(np.arange(20))))]:
    for kind in ['lag','error']:
        o=fit(inc_wp,x,Wk,kind); print('WP_all20',wn,kind,{k:round(float(v),4) for k,v in o.items()})
