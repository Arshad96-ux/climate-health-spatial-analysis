# RECONSTRUCTED on 19 Dec 2026. The original figures.py was not recoverable, only the later edits made to it.
# Colours, titles, class breaks method, scale bar and scatter annotation follow those edits; layout details may differ
# from the published figures. The original is in DRI_final_rasters_and_scripts.zip (see README).
import numpy as np, pickle, json, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from scipy import stats
os.makedirs('../figs',exist_ok=True)
D=dict(np.load('../vars.npz')); I=dict(np.load('../indices_v3.npz')); S=pickle.load(open('../scores_v3.pkl','rb')); blk=np.load('../blk.npy')
names,R=pickle.load(open('../blkinfo.pkl','rb')); T6,res=pickle.load(open('../table6_v3.pkl','rb')); WPd=pickle.load(open('../worldpop.pkl','rb'))
cases=np.array([json.load(open('../cases2025.json'))[n] for n in names]); inc=cases/WPd['wp']*1e5
_src=open('analyse_v3.py').read(); exec(_src[_src.index('def jenks'):_src.index('def classify')])   # same Jenks routine as the analysis
SEQ5=['#00c5ff','#38a800','#ffff00','#e61607','#730000']; LAB5=['Very Low','Low','Moderate','High','Very High']
inb=blk>0; rows=np.where(inb.any(1))[0]; cols=np.where(inb.any(0))[0]
r0,r1,c0,c1=max(0,rows[0]-15),min(blk.shape[0],rows[-1]+16),max(0,cols[0]-15),min(blk.shape[1],cols[-1]+16)
B=blk[r0:r1,c0:c1]
def crop(a): a=a.astype(float).copy(); a[~inb]=np.nan; return a[r0:r1,c0:c1]
edge=np.zeros(B.shape,bool); edge[:-1]|=B[:-1]!=B[1:]; edge[:,:-1]|=B[:,:-1]!=B[:,1:]
def deco(ax,title):
    e=np.where(edge,1.0,np.nan); ax.imshow(e,cmap=ListedColormap(['#333333']),interpolation='nearest'); ax.set_title(title,fontsize=10,loc='left'); ax.axis('off')
    h,w=B.shape; x0=0.02*w; y0=0.985*h; L=20000/30
    ax.plot([x0,x0+L],[y0,y0],color='k',lw=2.5,clip_on=False); ax.text(x0+L/2,y0-0.012*h,'20 km',ha='center',va='bottom',fontsize=7)
    ax.annotate('N',xy=(0.95,0.99),xytext=(0.95,0.91),xycoords='axes fraction',ha='center',fontsize=9,arrowprops=dict(arrowstyle='-|>',color='k'))
def cont(ax,a,cmap,title):
    v=crop(a); lo,hi=np.nanpercentile(v,[1,99]); im=ax.imshow(v,cmap=cmap,vmin=lo,vmax=hi,interpolation='nearest'); plt.colorbar(im,ax=ax,shrink=0.6,pad=0.02); deco(ax,title)
def classes(ax,a,colors,labels,title,lt=None):
    ax.imshow(crop(a),cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(0.5,len(colors)+1),len(colors)),interpolation='nearest'); deco(ax,title)
    ax.legend(handles=[Patch(fc=c,ec='0.3',lw=0.4,label=l) for c,l in zip(colors,labels)],loc='center left',bbox_to_anchor=(0.97,0.5),fontsize=7,frameon=False,title=lt,title_fontsize=7.5)
def classify(v,br): c=np.digitize(v,br)+1.0; c[np.isnan(v)]=np.nan; return c
def save(f): plt.savefig(f'../figs/{f}.png',dpi=300,bbox_inches='tight'); plt.close()
# Figure 3: environmental predictors
fig,ax=plt.subplots(2,3,figsize=(12.5,9.5))
cont(ax[0,0],D['LST'],'inferno','(a) LST (°C, 2025 annual mean)'); cont(ax[0,1],D['Rain'],'Blues','(b) Rainfall (mm, 2025 annual total, IMD)'); cont(ax[0,2],D['NDVI'],'RdYlGn','(c) NDVI')
cont(ax[1,0],D['MNDWI'],'BrBG','(d) MNDWI'); cont(ax[1,1],D['NDBI'],'PuOr_r','(e) NDBI')
classes(ax[1,2],D['LULC'],['#0044bb','#d73027','#ffff00','#006400','#d9b38c'],['Water','Built-up','Agriculture','Vegetation','Open space'],'(f) LULC'); save('Figure3')
# Figure 4: hazard and vulnerability predictors
fig,ax=plt.subplots(3,3,figsize=(12.5,13.5)); A=ax.ravel()
cont(A[0],D['DEM'],'terrain','(a) Elevation (m)'); cont(A[1],D['Slope'],'YlOrBr','(b) Slope (°)'); cont(A[2],D['Aspect'],'twilight','(c) Aspect (°)'); cont(A[3],D['TWI'],'YlGnBu','(d) TWI')
for k,l,a in [('DistRiver','(e) Distance to river (score)',A[4]),('Pop','(f) Population density (score)',A[5]),('HH','(g) Household density (score)',A[6]),('HF','(h) Distance to health facility (score)',A[7])]: classes(a,S[k],SEQ5,['1','2','3','4','5'],l)
A[8].axis('off'); save('Figure4')
# Figure 5: ESI, VI, HI (Jenks breaks computed separately for each index)
rng=np.random.default_rng(2026); fig,ax=plt.subplots(1,3,figsize=(14,6.4))
for a,(k,t) in zip(ax,[('ESI','(a) Environmental Suitability Index'),('VI','(b) Vulnerability Index'),('HI','(c) Hazard Index')]):
    v=I[k][inb]; v=v[~np.isnan(v)]; br=jenks(rng.choice(v,4000,replace=False)); classes(a,classify(I[k],br),SEQ5,LAB5,t,k)
save('Figure5')
# Figure 6: DRI classes with block numbers; Figure 7: area per class
fig,ax=plt.subplots(figsize=(8.5,9)); classes(ax,classify(I['DRI'],res['DRI']['breaks']),SEQ5,LAB5,'Dengue Risk Index','DRI class')
for i in range(20): y,x=np.argwhere(B==i+1).mean(0); ax.text(x,y,str(i+1),ha='center',va='center',fontsize=8,fontweight='bold',bbox=dict(fc='white',ec='none',alpha=0.7,pad=1))
ax.text(1.02,0.99,'\n'.join(f'{i+1}. {n}' for i,n in enumerate(names)),transform=ax.transAxes,va='top',fontsize=7); ax.get_legend().set_bbox_to_anchor((0.97,0.2)); save('Figure6')
fig,ax=plt.subplots(figsize=(7,4)); ar=res['DRI']['area_km2']; b=ax.bar(LAB5,ar,color=SEQ5,ec='0.3'); ax.bar_label(b,[f'{x:,.1f} km²\n({p:.2f}%)' for x,p in zip(ar,res['DRI']['area_pct'])],fontsize=8); ax.set_ylim(0,max(ar)*1.2); ax.set_ylabel('Area (km²)'); save('Figure7')
# Figure 8 (Supplementary Figure S1): DRI versus incidence
x=T6['DRI']; b1,b0=np.polyfit(x,inc,1); r,p=stats.pearsonr(x,inc); rs,ps=stats.spearmanr(x,inc)
fig,ax=plt.subplots(figsize=(7,5)); ax.scatter(x,inc,c='#1f4e79',s=28); xs=np.linspace(x.min(),x.max(),50); ax.plot(xs,b0+b1*xs,color='#c0392b')
for i in range(20): ax.annotate(names[i],(x[i],inc[i]),xytext=(4,3),textcoords='offset points',fontsize=7.5,color='0.25')
ax.text(0.02,0.98,f'n = 20; Pearson r = {r:.2f} (p = {p:.2f}); Spearman ρ = {rs:.2f} (p = {ps:.2f})\nIncidence = {b0:.2f} + {b1:.2f} × DRI;  R² = {r**2:.2f}',transform=ax.transAxes,va='top',fontsize=8,bbox=dict(fc='white',ec='0.8',lw=0.5))
ax.set_xlabel('Block mean DRI (1–5 scale)'); ax.set_ylabel('Dengue incidence per 100,000 (2025)'); save('Figure8'); print('figures ok')
