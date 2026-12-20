import numpy as np, pickle, json
D=dict(np.load('../vars.npz')); blk=np.load('../blk.npy'); names,R=pickle.load(open('../blkinfo.pkl','rb'))
inb=blk>0
RI={3:0.58,4:0.90,5:1.12,6:1.24,7:1.32,8:1.41}
def ahp(M):
    M=np.array(M,float); ev,V=np.linalg.eig(M); i=np.argmax(ev.real); w=np.abs(V[:,i].real); w/=w.sum()
    lam=ev.real[i]; n=len(M); CI=(lam-n)/(n-1); return w,lam,CI,CI/RI[n]
f=lambda s: eval(s) if isinstance(s,str) else s
E8=['LST','RH','Rain','NDVI','NDMI','MNDWI','NDBI','LULC']
S2=[[1,2,3,8,7,6,9,4],[1/2,1,2,7,6,5,8,3],[1/3,1/2,1,6,5,4,7,2],[1/8,1/7,1/6,1,1/2,1/3,2,1/4],[1/7,1/6,1/5,2,1,1/2,3,1/2],[1/6,1/5,1/4,3,2,1,4,1],[1/9,1/8,1/7,1/2,1/3,1/4,1,1/5],[1/4,1/3,1/2,4,2,1,5,1]]
H5=['DEM','Slope','Aspect','TWI','DistRiver']
S4=[[1,3,5,1/2,1/3],[1/3,1,3,1/4,1/5],[1/5,1/3,1,1/6,1/7],[2,4,6,1,2],[3,5,7,1/2,1]]
V3=['Pop','HH','HF']; S6=[[1,3,2],[1/3,1,1/2],[1/2,2,1]]
T3=['ESI','HI','VI']; S8=[[1,3,2],[1/3,1,1/2],[1/2,2,1]]
keep=[0,2,3,5,6,7]; E6=[E8[i] for i in keep]; S2r=np.array(S2)[np.ix_(keep,keep)]
out={}
for lab,M,names_ in [('ESI8',S2,E8),('ESI6',S2r,E6),('HI',S4,H5),('VI',S6,V3),('DRI',S8,T3)]:
    w,lam,CI,CR=ahp(M); out[lab]=dict(zip(names_,w)); print(lab,{k:round(v,3) for k,v in zip(names_,w)},'lmax %.3f CI %.4f CR %.4f'%(lam,CI,CR))
    out[lab+'_stats']=(lam,CI,RI[len(M)],CR)
json.dump({k:(v if isinstance(v,dict) else list(v)) for k,v in out.items()},open('../ahp.json','w'),indent=1)
# ---- reclassification (S1a equal-interval thresholds, directions from S11) ----
S1a={'LST':(22.97,45.48,1),'Rain':(277.09,1033.43,1),'RH':(46.78,51.90,1),'NDVI':(-0.26,0.86,1),'NDMI':(-0.27,0.73,1),'MNDWI':(-0.56,0.69,1),'NDBI':(-0.73,0.27,1),
     'DEM':(62.12,117.18,-1),'Slope':(0,27.47,-1),'TWI':(0.28,0.69,1)}
def eqint(v,lo,hi,d):
    s=np.clip(np.floor((v-lo)/((hi-lo)/5))+1,1,5)
    if d==-1: s=6-s
    s[np.isnan(v)]=np.nan; return s.astype('float32')
S={k:eqint(D[k],*S1a[k]) for k in S1a}
a=D['Aspect']; s=np.full(a.shape,np.nan,'float32')      # circular 5-sector aspect (warmer south-facing = higher)
s[(a>=337.5)|(a<22.5)]=1; s[((a>=22.5)&(a<67.5))|((a>=292.5)&(a<337.5))]=2
s[((a>=67.5)&(a<112.5))|((a>=247.5)&(a<292.5))]=3; s[((a>=112.5)&(a<157.5))|((a>=202.5)&(a<247.5))]=4; s[(a>=157.5)&(a<202.5)]=5
S['Aspect']=s
_lm=np.zeros(6,'float32'); _lm[[1,2,3,4,5]]=[5,4,2,3,1]
S['LULC']=_lm[np.clip(np.nan_to_num(D['LULC']),0,5).astype(int)]; S['LULC'][~np.isin(D['LULC'],[1,2,3,4,5])]=np.nan  # GEE codes 1 Water,2 Built-up,3 Agriculture,4 Vegetation,5 Open -> S1a scores 5,4,2,3,1
S['DistRiver']=(6-D['DistRiver']).astype('float32')  # band 1 = nearest (0-1.6 km) -> score 5 (S11: negative)
for k in ['Pop','HH','HF']: S[k]=D[k]
# ---- v3: population density from WorldPop 2025 (block totals / polygon area), Jenks 5 classes on 20 blocks ----
WPd=pickle.load(open('../worldpop.pkl','rb')); dens=WPd['wp']/WPd['area']
def jenks_small(x,k=5):
    x=np.sort(x); n=len(x); best=(np.inf,None)
    import itertools
    for cuts in itertools.combinations(range(1,n),k-1):
        segs=np.split(x,cuts); v=sum(((s_-s_.mean())**2).sum() for s_ in segs)
        if v<best[0]: best=(v,[s_[0] for s_ in segs[1:]])
    return best[1]
brP=jenks_small(dens); popcls=np.digitize(dens,brP)+1
print('WorldPop density breaks (lower bounds of classes 2-5):',np.round(brP,0)); print('pop class by block',dict(zip(names,popcls)))
P=np.full(blk.shape,np.nan,'float32')
for i in range(20): P[blk==i+1]=popcls[i]
S['Pop']=P; json.dump({'breaks':[float(b) for b in brP],'dens':dens.tolist(),'cls':popcls.tolist()},open('../pop_wp.json','w'))              # HF band 1 = nearest -> score 1 (farther = more vulnerable, as in manuscript)
for k in S: print(k,'class % in district',[round(float(np.mean(S[k][inb]==c))*100,1) for c in range(1,6)])
def wlc(w): 
    tot=sum(w[k]*S[k] for k in w); return tot.astype('float32')
IDX={'ESI8':wlc(out['ESI8']),'ESI':wlc(out['ESI6']),'HI':wlc(out['HI']),'VI':wlc(out['VI'])}
wd=out['DRI']; IDX['DRI']=(wd['ESI']*IDX['ESI']+wd['HI']*IDX['HI']+wd['VI']*IDX['VI']).astype('float32')
IDX['DRI_ESI8']=(wd['ESI']*IDX['ESI8']+wd['HI']*IDX['HI']+wd['VI']*IDX['VI']).astype('float32')
for k,v in IDX.items(): v[~inb]=np.nan; print(k,'range %.3f-%.3f mean %.3f'%(np.nanmin(v),np.nanmax(v),np.nanmean(v)))
np.savez_compressed('../indices_v3.npz',**IDX); pickle.dump(S,open('../scores_v3.pkl','wb'))
