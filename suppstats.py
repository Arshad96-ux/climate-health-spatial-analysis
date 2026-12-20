import numpy as np, pickle, json
from scipy import stats
D=dict(np.load('../vars.npz')); I=dict(np.load('../indices_v3.npz')); S=pickle.load(open('../scores_v3.pkl','rb'))
blk=np.load('../blk.npy'); inb=blk>0; names,R=pickle.load(open('../blkinfo.pkl','rb'))
T6,res=pickle.load(open('../table6_v3.pkl','rb')); WPd=pickle.load(open('../worldpop.pkl','rb')); ahp=json.load(open('../ahp.json'))
out={}
# S19 pixel summary within district
S19={}
for k in ['LST','Rain','RH','NDVI','NDMI','MNDWI','NDBI','DEM','Slope','Aspect','TWI']:
    v=D[k][inb]; v=v[~np.isnan(v)]; S19[k]=[float(v.min()),float(v.max()),float(v.mean()),float(v.std())]
out['S19']=S19
# zonal stats
def zon(a):
    r=[]
    for i in range(20):
        v=a[blk==i+1]; v=v[~np.isnan(v)]; r.append([int(v.size),float(v.min()),float(v.max()),float(v.mean()),float(np.median(v)),float(v.std())])
    return r
out['zonal']={k:zon(I[k]) for k in ['ESI','HI','VI','DRI']}
# block means of raw hazard vars
bm=lambda a:np.array([np.nanmean(a[blk==i+1]) for i in range(20)])
out['blockmeans']={k:bm(D[k]).tolist() for k in ['DEM','Slope','TWI','LST','Rain','NDVI','MNDWI','NDBI']}
# correlations pixel sample
rng=np.random.default_rng(11); idx=np.flatnonzero(inb.ravel()); idx=rng.choice(idx,200000,replace=False)
def cm(keys,src):
    X=np.array([src[k].ravel()[idx] for k in keys]); ok=~np.isnan(X).any(0); X=X[:,ok]
    return {'keys':keys,'pearson':np.corrcoef(X).tolist(),'spearman':stats.spearmanr(X.T)[0].tolist()}
out['corrESI']=cm(['LST','Rain','Rain_old','RH','NDVI','NDMI','MNDWI','NDBI'],D)
Sc={k:S[k] for k in ['DEM','Slope','Aspect','TWI','DistRiver']}
out['corrHI']=cm(['DEM','Slope','Aspect','TWI','DistRiver'],Sc)
out['corrHI_raw']=cm(['DEM','Slope','TWI'],D)
# VI block-level
dens=WPd['wp']/WPd['area']; hh=np.array([r['HH__densit'] for r in R]); hf=bm(D['HF'])
X=np.array([dens,hh,hf]); out['corrVI']={'keys':['PopDensity_WorldPop2025','HouseholdDensity_Census2011','DistHF_meanband'],'pearson':np.corrcoef(X).tolist(),'spearman':stats.spearmanr(X.T)[0].tolist(),
  'dens':dens.tolist(),'hh':hh.tolist(),'hf':hf.tolist()}
# eta^2 LULC
L=D['LULC'].ravel()[idx]; eta={}
for k in ['MNDWI','NDVI','NDBI','LST','Rain']:
    v=D[k].ravel()[idx]; ok=~np.isnan(v)&~np.isnan(L); vv=v[ok]; ll=L[ok]
    ssb=sum(((vv[ll==c].mean()-vv.mean())**2)*(ll==c).sum() for c in range(1,6)); eta[k]=float(ssb/((vv-vv.mean())**2).sum())
out['eta2']=eta
# S17 per-criterion sensitivity
wd=ahp['DRI']; base=T6['DRI']; top=set(np.argsort(-base)[:5])
def idxmean(w): return sum(w[k]*bm(S[k]) for k in w)
comp={'ESI':ahp['ESI6'],'HI':ahp['HI'],'VI':ahp['VI']}
bms={k:{kk:bm(S[kk]) for kk in comp[k]} for k in comp}
S17=[]
for th,w in comp.items():
    for crit in w:
        row=[th,crit,w[crit]]
        for f in (0.9,1.1):
            w2=dict(w); w2[crit]*=f; s=sum(w2.values()); w2={k:v/s for k,v in w2.items()}
            ind={t:sum(comp[t][k]*bms[t][k] for k in comp[t]) for t in comp}; ind[th]=sum(w2[k]*bms[th][k] for k in w2)
            d=wd['ESI']*ind['ESI']+wd['HI']*ind['HI']+wd['VI']*ind['VI']
            row+= [float((d.mean()-base.mean())/base.mean()*100),float(stats.spearmanr(base,d)[0]),len(top&set(np.argsort(-d)[:5]))]
        S17.append(row)
out['S17']=S17
# check block-mean linearity consistency
ind={t:sum(comp[t][k]*bms[t][k] for k in comp[t]) for t in comp}
print('max |blockmean ESI via scores - T6|',np.abs(ind['ESI']-T6['ESI']).max(), np.abs(ind['VI']-T6['VI']).max())
json.dump(out,open('../suppstats.json','w'))
print('S19',{k:[round(x,2) for x in v] for k,v in S19.items()})
for k in ['DEM','Slope','TWI']: v=np.array(out['blockmeans'][k]); print(k,'block range %.2f-%.2f mean %.2f sd %.2f'%(v.min(),v.max(),v.mean(),v.std(ddof=1)))
print('dens range %.0f-%.0f mean %.0f sd %.0f; median %.0f'%(dens.min(),dens.max(),dens.mean(),dens.std(ddof=1),np.median(dens)))
print('corrVI pearson',np.round(out['corrVI']['pearson'],3)); print('corrHI',np.round(out['corrHI']['pearson'],2)); print('corrHI raw',np.round(out['corrHI_raw']['pearson'],2))
print('corrESI',np.round(out['corrESI']['pearson'],3)); print('eta',eta)
for r in S17: print([r[0],r[1],round(r[2],3)]+[round(x,3) if isinstance(x,float) else x for x in r[3:]])
