import numpy as np, pickle, json
from scipy import stats, optimize
IDX=dict(np.load('../indices_v3.npz')); blk=np.load('../blk.npy'); names,R=pickle.load(open('../blkinfo.pkl','rb'))
inb=blk>0; rng=np.random.default_rng(2026)
def jenks(vals,k=5):
    x=np.sort(vals); n=len(x)
    cs=np.r_[0,np.cumsum(x)]; cs2=np.r_[0,np.cumsum(x*x)]
    def ssd(i,j): s=cs[j+1]-cs[i]; s2=cs2[j+1]-cs2[i]; m=j-i+1; return s2-s*s/m
    I=np.arange(n)
    cost=np.full((k,n),np.inf); arg=np.zeros((k,n),int)
    cost[0]=[ssd(0,j) for j in range(n)]
    for c in range(1,k):
        for j in range(c,n):
            i=np.arange(c,j+1); v=cost[c-1][i-1]+(cs2[j+1]-cs2[i]-(cs[j+1]-cs[i])**2/(j-i+1))
            b=np.argmin(v); cost[c,j]=v[b]; arg[c,j]=i[b]
    br=[]; j=n-1
    for c in range(k-1,0,-1): i=arg[c,j]; br.append(x[i]); j=i-1
    return sorted(br)
def classify(v,br):
    c=np.digitize(v,br)+1; c=c.astype(float); c[np.isnan(v)]=np.nan; return c
res={}
bm=lambda v:np.array([np.nanmean(v[blk==i+1]) for i in range(20)])
for key in ['DRI','DRI_ESI8']:
    v=IDX[key][inb]; v=v[~np.isnan(v)]
    samp=rng.choice(v,4000,replace=False); br=jenks(samp)
    cls=classify(IDX[key],br); area=[float(np.sum(cls[inb]==c)*900/1e6) for c in range(1,6)]
    res[key]=dict(breaks=[float(b) for b in br],area_km2=area,area_pct=[a/sum(area)*100 for a in area],min=float(v.min()),max=float(v.max()))
    print(key,'breaks',np.round(br,3),'area km2',np.round(area,1),'%',np.round(res[key]['area_pct'],2))
    if key=='DRI': np.save('../dri_class_v3.npy',cls.astype('float32'))
T6={k:bm(IDX[k]) for k in ['ESI','HI','VI','DRI','ESI8','DRI_ESI8']}
pickle.dump((T6,res),open('../table6_v3.pkl','wb'))
order=np.argsort(-T6['DRI']); brD=res['DRI']['breaks']
lab=['Very Low','Low','Moderate','High','Very High']
print('\nRank Block          ESI    HI     VI     DRI   class(block-mean)  | old-8var DRI')
for r,i in enumerate(order,1):
    c=lab[int(np.digitize(T6['DRI'][i],brD))]
    print(f"{r:3d} {names[i]:14s}{T6['ESI'][i]:6.3f}{T6['HI'][i]:7.3f}{T6['VI'][i]:7.3f}{T6['DRI'][i]:7.3f}  {c:10s} | {T6['DRI_ESI8'][i]:.3f}")
