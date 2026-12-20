import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Serif'})
fig=plt.figure(figsize=(14,6.9)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,140); ax.set_ylim(0,69); ax.axis('off')
C={'env':'#e8f4e3','haz':'#fdf1dc','vul':'#fbe4e4','dis':'#e3eef9','pro':'#eeeeee','ahp':'#fff4e0','idx':'#e8f4e3','dri':'#fde0dd','map':'#efe6f6','val':'#e3eef9'}
def box(x,y,w,h,title,lines,col,fs=10.5,tfs=11.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.25,rounding_size=1.2',fc=col,ec='0.35',lw=1))
    ax.text(x+w/2,y+h-1.6,title,ha='center',va='top',fontsize=tfs,fontweight='bold')
    ax.text(x+1.4,y+h-5.2,'\n'.join(lines),ha='left',va='top',fontsize=fs,linespacing=1.35)
def arrow(x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',lw=1.3,color='0.25'))
ax.text(70,68.2,'1. DATA COLLECTION (2025)',ha='center',va='top',fontsize=13,fontweight='bold')
box(2,40,30,25,'Environmental Suitability (6)',['• LST (Landsat-8/9, annual mean)','• Rainfall (IMD 0.25°, annual total)','• NDVI','• MNDWI','• NDBI','• LULC (Random Forest)','  Excluded after screening:','  RH (identical to initial rainfall layer),','  NDMI (r = −1.00 with NDBI), PV'],C['env'],fs=9.6)
box(34,40,26,25,'Hazard (5)',['• Elevation (Copernicus DEM)','• Slope','• Aspect (circular sectors)','• Topographic Wetness Index','• Distance to river'],C['haz'],fs=9.8)
box(62,40,30,25,'Vulnerability (3)',['• Population density','  (WorldPop 2025)','• Household density','  (Census 2011)','• Distance to health','  facilities'],C['vul'],fs=9.8)
box(94,40,44,25,'Disease and population data',['• Laboratory-confirmed dengue','  cases, 2025 (n = 225), 20 blocks','• Block populations 2025 (WorldPop)','  → incidence per 100,000','• Block boundaries (UTM 44N)'],C['dis'],fs=9.8)
box(2,21,40,15,'2. PRE-PROCESSING',['• Reproject to EPSG:32644','• Resample to common 30 m grid','• Reclassify to 1–5 suitability','  (direction set a priori)'],C['pro'],fs=9.8)
box(46,21,38,15,'3. AHP WEIGHTING',['• Expert pairwise comparisons','• Principal-eigenvector weights','• Consistency ratio < 0.10'],C['ahp'],fs=9.8)
box(88,21,40,15,'4. THEMATIC INDICES (WLC)',['• Environmental Suitability (ESI)','• Hazard (HI)','• Vulnerability (VI)','  (all on a 1–5 scale)'],C['idx'],fs=9.8)
box(2,2,40,15,'5. DENGUE RISK INDEX',['DRI = 0.540·ESI + 0.163·HI + 0.297·VI','• Jenks Natural Breaks → 5 relative','  classes (district-specific)','• Weight sensitivity analysis'],C['dri'],fs=9.8)
box(46,2,92,15,'6. SPATIAL CONCORDANCE ASSESSMENT (block level, n = 20)',['• Zonal mean DRI vs incidence: Pearson r (bootstrap CI), Spearman ρ, Kendall τ, OLS (R², RMSE, MAE)','• Assumptions: Shapiro–Wilk, Breusch–Pagan; influence: Cook\'s distance, leave-one-out','• Count model: negative binomial with population offset (IRR)','• Spatial dependence: global Moran\'s I (queen, KNN-4), LM-error / LM-lag tests'],C['val'],fs=9.8)
for x in (17,47,77): arrow(x,39.6,x if x<40 else 22,36.6) if x==17 else None
arrow(47,39.6,30,36.6); arrow(77,39.6,34,36.6)
arrow(42,28.5,45.5,28.5); arrow(84,28.5,87.5,28.5); arrow(108,20.6,30,17.6); arrow(42,9.5,45.5,9.5)
ax.plot([135,135],[39.6,21.5],color='0.25',lw=1.3); arrow(135,21.5,135,17.6)
plt.savefig('../figs/Figure2.png',dpi=250); print('ok')
