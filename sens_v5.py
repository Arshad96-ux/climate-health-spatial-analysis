import numpy as np, pickle, json
from scipy import stats
from scipy.io import netcdf_file
from scipy import ndimage
from gridlib import *
W_='../'
names,R=pickle.load(open(W_+'blkinfo.pkl','rb')); T6,res=pickle.load(open(W_+'table6_v3.pkl','rb')); WPd=pickle.load(open(W_+'worldpop.pkl','rb'))
S=pickle.load(open(W_+'scores_v3.pkl','rb')); ahp=json.load(open(W_+'ahp.json')); blk=np.load(W_+'blk.npy')
c=np.array([json.load(open(W_+'cases2025.json'))[n] for n in names]); inc=c/WPd['wp']*1e5
E,H,V=T6['ESI'],T6['HI'],T6['VI']; base=T6['DRI']; top=set(np.argsort(-base)[:5]); w0=np.array([0.540,0.163,0.297])
rows=[]
def row(name,w,d): return [name,*[float(x) for x in np.round(w,3)],float(stats.spearmanr(base,d)[0]),f'{len(top&set(np.argsort(-d)[:5]))}/5',float(stats.pearsonr(d,inc)[0]),float(stats.spearmanr(d,inc)[0])]
rows.append(row('Baseline AHP',w0,base)); rows.append(row('Equal weights',np.ones(3)/3,(E+H+V)/3))
for t in ['ESI','VI','HI']:
    for sgn in '+−':
        i={'ESI':0,'HI':1,'VI':2}[t]; w=w0.copy(); w[i]*=1.2 if sgn=='+' else 0.8; w/=w.sum(); rows.append(row(f'{t} {sgn}20%',w,w[0]*E+w[1]*H+w[2]*V))
rows.append(row('8-criterion ESI (RH, NDMI retained)',w0,T6['DRI_ESI8']))
# monsoon-season rainfall (Jun–Oct) scenario
f=netcdf_file(W_+'rain/RF25_ind2025_rfp25.nc','r',mmap=False)
lon=f.variables['LONGITUDE'][:].copy(); lat=f.variables['LATITUDE'][:].copy(); Rr=f.variables['RAINFALL'][:].astype(float); Rr[Rr<=-998]=np.nan
import datetime; t=f.variables['TIME'][:]; mo=np.array([(datetime.date(1900,12,31)+datetime.timedelta(days=int(x))).month for x in t])
ms=np.nansum(Rr[(mo>=6)&(mo<=10)],0)
X,Y=target_centres(); la,lo=utm_to_ll(X,Y)
rain_s=ndimage.map_coordinates(ms,[(la-lat[0])/(lat[1]-lat[0]),(lo-lon[0])/(lon[1]-lon[0])],order=1)
inb=blk>0; v=rain_s[inb]; lo_,hi_=v.min(),v.max()
sc=np.clip(np.floor((rain_s-lo_)/((hi_-lo_)/5))+1,1,5)
w=ahp['ESI6']; bm=lambda a:np.array([np.nanmean(a[blk==i+1]) for i in range(20)])
esi_s=sum(w[k]*bm(S[k]) for k in w if k!='Rain')+w['Rain']*bm(sc)
d=w0[0]*esi_s+w0[1]*H+w0[2]*V
rows.append(row('Rainfall as Jun–Oct total (transmission season)',w0,d))
print('monsoon range %.0f-%.0f'%(lo_,hi_))
for r in rows: print([r[0]]+[round(x,3) if isinstance(x,float) else x for x in r[1:]])
json.dump(rows,open(W_+'S16_rows.json','w'))
import math; print('detectable r',math.tanh((1.959964+0.841621)/math.sqrt(17)))
