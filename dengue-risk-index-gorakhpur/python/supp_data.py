import numpy as np, pickle, json
from scipy import stats
W_='../'
names,R=pickle.load(open(W_+'blkinfo.pkl','rb')); T6,res=pickle.load(open(W_+'table6_v3.pkl','rb')); WPd=pickle.load(open(W_+'worldpop.pkl','rb'))
ahp=json.load(open(W_+'ahp.json')); ss=json.load(open(W_+'suppstats.json')); popj=json.load(open(W_+'pop_wp.json'))
ALL,Wm,sets=pickle.load(open(W_+'stats_v4.pkl','rb')); S16=json.load(open(W_+'S16_rows.json'))
cases=np.array([json.load(open(W_+'cases2025.json'))[n] for n in names]); wp=WPd['wp']; area=WPd['area']; inc=cases/wp*1e5
cen=np.array([r['Population'] for r in R]); hh=np.array([r['HH__densit'] for r in R])
b1,b0=np.polyfit(T6['DRI'],inc,1); est=b0+b1*T6['DRI']
LBL={'Rain':'Rainfall (IMD)','Rain_old':'Rainfall, initial ERA5 layer','RH':'Relative humidity'}
f=lambda x,d=3: (f'{x:.{d}f}').replace('-','−')
T=[]
def add(num,title,header,rows,note=None,widths=None): T.append(dict(num=num,title=title,header=header,rows=[[str(c) for c in r] for r in rows],note=note,widths=widths))
# S1
add('S1','Reclassification criteria, suitability direction, and scientific basis used for standardizing the 14 retained predictor variables and the thematic indices.',
 ['Domain','Predictor variable','Native resolution','Scale','Direction','Scientific basis of classification'],
 [['ESI','Land Surface Temperature (LST)','30 m','1–5','Positive','Temperature regulates Aedes development, survival, biting activity, and dengue virus replication (Brady et al., 2014; Mordecai et al., 2017).'],
  ['ESI','Rainfall (IMD gridded, 2025 annual total)','0.25° (~25 km)','1–5','Positive','Rainfall creates and replenishes breeding habitats (Lowe et al., 2018; Morin et al., 2013).'],
  ['ESI','NDVI','30 m','1–5','Positive','Vegetation density influences habitat suitability and local microclimate.'],
  ['ESI','MNDWI','30 m','1–5','Positive','Surface-water distribution indicates potential breeding habitats.'],
  ['ESI','NDBI','30 m','1–5','Positive','Built-up environments are associated with Aedes aegypti breeding and human exposure.'],
  ['ESI','Land Use/Land Cover (LULC)','30 m','1–5','Categorical','Land-cover classes differ in habitat suitability and human–vector contact.'],
  ['HI','Elevation (DEM)','30 m','1–5','Negative','Low-lying areas accumulate water and drainage.'],
  ['HI','Slope','30 m','1–5','Negative','Flat terrain retains surface water.'],
  ['HI','Aspect','30 m','1–5','Circular sectors','South-facing slopes receive more solar radiation (warmer); scored by direction, not degree.'],
  ['HI','Topographic Wetness Index (TWI)','30 m','1–5','Positive','Indicates potential water accumulation.'],
  ['HI','Distance to river','Vector (30 m grid)','1–5','Negative','Proximity to rivers increases moisture and breeding habitats.'],
  ['VI','Population density (WorldPop 2025)','~100 m, aggregated to block','1–5','Positive','Population concentration increases human exposure.'],
  ['VI','Household density (Census 2011)','Block level','1–5','Positive','Residential clustering enhances human–vector contact.'],
  ['VI','Distance to health facilities','Vector (30 m grid)','1–5','Positive (farther = more vulnerable)','Poorer access delays diagnosis and case management.'],
  ['DRI','ESI, HI, VI','30 m','1–5 (continuous)','Positive','Weighted linear combination of thematic indices (AHP weights).']],
 'Relative humidity, NDMI, and Percent Vegetation were screened out as redundant (Supplementary Table S14). All thematic indices and the DRI are weighted means of 1–5 scores and therefore remain on the 1–5 scale without further rescaling.',[8,22,14,8,14,34])
# S1a
rows=[]
def eq(lo,hi,d=2): 
    st=(hi-lo)/5; return [f'{lo+k*st:.{d}f} – {lo+(k+1)*st:.{d}f}' for k in range(5)]
for nm,lo,hi,dr,d in [('LST (°C)',22.97,45.48,1,2),('Rainfall, 2025 annual total (mm)',277.09,1033.43,1,0),('NDVI',-0.26,0.86,1,2),('MNDWI',-0.56,0.69,1,2),('NDBI',-0.73,0.27,1,2),('Elevation (m)',62.12,117.18,-1,2),('Slope (°)',0,27.47,-1,2),('TWI',0.28,0.69,1,2)]:
    c=eq(lo,hi,d); c=c if dr==1 else c[::-1]
    rows.append([nm,'Equal interval, '+('positive' if dr==1 else 'negative')]+[x.replace('-','−') for x in c])
rows.append(['Aspect (°)','Circular sectors','N: 337.5–22.5','NE/NW: 22.5–67.5, 292.5–337.5','E/W: 67.5–112.5, 247.5–292.5','SE/SW: 112.5–157.5, 202.5–247.5','S: 157.5–202.5'])
rows.append(['LULC','Categorical','Open space','Agriculture','Vegetation','Built-up','Water'])
rows.append(['Distance to river (km)','Buffer bands, negative','6.4–8.0','4.8–6.4','3.2–4.8','1.6–3.2','0–1.6'])
rows.append(['Distance to health facility (km)','Buffer bands, positive','0–1.2','1.2–2.4','2.4–3.6','3.6–4.8','4.8–6.0'])
br=popj['breaks']; dmin=min(popj['dens']); dmax=max(popj['dens'])
rows.append(['Population density 2025 (persons/km²)','Jenks (20 blocks), positive',f'{dmin:,.0f} – {br[0]-1:,.0f}',f'{br[0]:,.0f} – {br[1]-1:,.0f}',f'{br[1]:,.0f} – {br[2]-1:,.0f}',f'{br[2]:,.0f} – 2,468',f'{br[3]:,.0f} (Chargawan)'])
rows.append(['Household density (households/km²)','Equal interval, positive']+eq(99.40,228.60))
add('S1a','Numeric and categorical thresholds used to convert each retained predictor to the 1–5 suitability score (1 = Very Low, 5 = Very High).',['Variable','Method, direction','Score 1','Score 2','Score 3','Score 4','Score 5'],rows,
 'Equal-interval classes span the observed district minimum to maximum. For negatively scored variables the lowest values receive score 5. Aspect sectors: the north sector is continuous across 0°/360°. Population density classes were derived by Jenks Natural Breaks across the 20 block values; household density by equal intervals. The earlier version of this table labelled all thresholds as Jenks breaks; the thresholds were in fact equal intervals, which is now stated correctly.',[20,18,12,12,12,12,12])
# S2
E6=['LST','Rainfall','NDVI','MNDWI','NDBI','LULC']
M=[['1','3','8','6','9','4'],['1/3','1','6','4','7','2'],['1/8','1/6','1','1/3','2','1/4'],['1/6','1/4','3','1','4','1'],['1/9','1/7','1/2','1/4','1','1/5'],['1/4','1/2','4','1','5','1']]
add('S2','Pairwise comparison matrix for the Environmental Suitability Index (ESI; six retained criteria).',['Criteria']+E6,[[E6[i]]+M[i] for i in range(6)],
 'The matrix is the 6 × 6 sub-matrix of the original expert consensus matrix after removal of relative humidity and NDMI (redundant criteria); expert judgements are unchanged. λmax = 6.224; CI = 0.045; RI = 1.24; CR = 0.036.')
w=ahp['ESI6']; mp={'LST':'LST','Rain':'Rainfall','NDVI':'NDVI','MNDWI':'MNDWI','NDBI':'NDBI','LULC':'LULC'}
add('S3','Final AHP weights for the ESI (principal-eigenvector method).',['Rank','Predictor variable','AHP weight'],[[k+1,mp[a],f'{b:.3f}'] for k,(a,b) in enumerate(sorted(w.items(),key=lambda t:-t[1]))],'CR = 0.036. For comparison, the original eight-criterion weights were LST 0.341, RH 0.241, rainfall 0.169, LULC 0.087, MNDWI 0.068, NDMI 0.044, NDVI 0.029, NDBI 0.021.')
H5=['Elevation','Slope','Aspect','TWI','Distance to river']
MH=[['1','3','5','1/2','1/3'],['1/3','1','3','1/4','1/5'],['1/5','1/3','1','1/6','1/7'],['2','4','6','1','2'],['3','5','7','1/2','1']]
add('S4','Pairwise comparison matrix for the Hazard Index (HI).',['Criteria']+H5,[[H5[i]]+MH[i] for i in range(5)],'λmax = 5.225; CI = 0.056; RI = 1.12; CR = 0.050 (principal-eigenvector method).')
w=ahp['HI']; mh={'DEM':'Elevation','Slope':'Slope','Aspect':'Aspect','TWI':'TWI','DistRiver':'Distance to river'}
add('S5','Final AHP weights for the HI.',['Rank','Predictor variable','AHP weight'],[[k+1,mh[a],f'{b:.3f}'] for k,(a,b) in enumerate(sorted(w.items(),key=lambda t:-t[1]))],'Weights recomputed with the principal-eigenvector method (earlier approximate weights: TWI 0.367, distance to river 0.326, elevation 0.181, slope 0.079, aspect 0.047).')
V3=['Population density','Household density','Distance to health facilities']
add('S6','Pairwise comparison matrix for the Vulnerability Index (VI).',['Criteria']+V3,[[V3[0],'1','3','2'],[V3[1],'1/3','1','1/2'],[V3[2],'1/2','2','1']],'λmax = 3.009; CI = 0.0046; RI = 0.58; CR = 0.0079.')
w=ahp['VI']; mv={'Pop':'Population density','HH':'Household density','HF':'Distance to health facilities'}
add('S7','Final AHP weights for the VI.',['Rank','Predictor variable','AHP weight'],[[k+1,mv[a],f'{b:.3f}'] for k,(a,b) in enumerate(sorted(w.items(),key=lambda t:-t[1]))])
T3=['ESI','HI','VI']
add('S8','Pairwise comparison matrix for integrating the thematic indices into the DRI.',['Criteria']+T3,[['ESI','1','3','2'],['HI','1/3','1','1/2'],['VI','1/2','2','1']],'λmax = 3.009; CI = 0.0046; RI = 0.58; CR = 0.0079 (principal-eigenvector method).')
add('S9','Final AHP weights for constructing the DRI.',['Rank','Thematic index','AHP weight'],[[1,'Environmental Suitability Index (ESI)','0.540'],[2,'Vulnerability Index (VI)','0.297'],[3,'Hazard Index (HI)','0.163']],'DRI = 0.540·ESI + 0.163·HI + 0.297·VI (1–5 relative scale).')
add('S10','Summary of the GIS–AHP–WLC framework used to construct the DRI.',['Thematic index','Predictor variables','No.','Weighting','Integration','Output scale'],
 [['ESI','LST, rainfall, NDVI, MNDWI, NDBI, LULC','6','AHP','WLC','1–5'],['HI','Elevation, slope, aspect, TWI, distance to river','5','AHP','WLC','1–5'],['VI','Population density, household density, distance to health facilities','3','AHP','WLC','1–5'],['DRI','ESI, HI, VI','3','AHP','WLC; Jenks 5 relative classes','1–5']])
add('S11','Characteristics and expected relationship of predictor variables with dengue suitability.',['Domain','Predictor','Unit','Data source','Pre-processing','Expected relationship'],
 [['ESI','LST','°C','Landsat-8/9 TIRS','2025 annual mean composite','Positive'],['ESI','Rainfall','mm','IMD 0.25° daily gridded rainfall','2025 annual total (sum of daily values); bilinear resampling','Positive'],['ESI','NDVI','Index','Landsat-8/9','2025 annual mean','Positive'],['ESI','MNDWI','Index','Landsat-8/9','2025 annual mean','Positive'],['ESI','NDBI','Index','Landsat-8/9','2025 annual mean','Positive'],['ESI','LULC','Categorical','Landsat-8/9 (Random Forest)','Post-monsoon composite','Class-specific'],
  ['HI','Elevation','m','Copernicus DEM GLO-30 (OpenTopography)','—','Negative'],['HI','Slope','Degrees','Derived from DEM','Terrain analysis','Negative'],['HI','Aspect','Degrees','Derived from DEM','Circular sectors','Direction-specific (south = highest)'],['HI','TWI','Index','Derived from DEM','Hydrological modelling','Positive'],['HI','Distance to river','km','OpenStreetMap','Euclidean distance bands','Negative'],
  ['VI','Population density','Persons/km²','WorldPop R2025A','Block total / block area','Positive'],['VI','Household density','Households/km²','Census of India 2011','Block level','Positive'],['VI','Distance to health facilities','km','OpenStreetMap / Health Department','Euclidean distance bands','Positive (poorer access)']],
 'The earlier version listed distance to health facilities as "negative"; the scoring actually applied (and described in the main text) assigns higher vulnerability to greater distance.')
add('S12','Consistency statistics for the AHP pairwise comparison matrices (principal-eigenvector method).',['Matrix','No. of criteria','λmax','CI','RI','CR'],
 [['Environmental Suitability','6','6.224','0.045','1.24','0.036'],['Hazard','5','5.225','0.056','1.12','0.050'],['Vulnerability','3','3.009','0.0046','0.58','0.0079'],['DRI thematic','3','3.009','0.0046','0.58','0.0079']],'All CR < 0.10. This table supersedes the previous Tables S12 and S17 (approximate vs eigenvector audit).')
add('S13','Composition of the multidisciplinary expert panel used for AHP weight derivation.',['Discipline','No. of experts','Professional experience (years)'],
 [['Public Health','2','4–6'],['Epidemiology','1','5'],['Climatology','1','6'],['Environmental Science','1','4'],['GIS and Remote Sensing','1','3'],['Medical Geography','1','8'],['Vector-borne Disease (Entomology)','1','4'],['Total','8','3–8 (mean 5)']])
c=ss['corrESI']; K=c['keys']; P=np.array(c['pearson']); Sp=np.array(c['spearman']); ix=lambda k:K.index(k)
pairs=[('RH','Rain_old','Removed (RH): identical to the initial ERA5-Land rainfall layer, which was replaced by IMD rainfall'),('RH','Rain','RH not retained (provenance; see Methods)'),('NDMI','NDBI','Removed (NDMI): NDBI = −NDMI algebraically (same bands)'),('MNDWI','NDBI','Retained'),('NDVI','NDBI','Retained'),('NDVI','MNDWI','Retained'),('LST','NDBI','Retained'),('LST','NDVI','Retained'),('LST','Rain','Retained'),('Rain','NDVI','Retained')]
rows=[['ESI',f'{LBL.get(a,a)} – {LBL.get(b,b)}',f(P[ix(a),ix(b)]),f(Sp[ix(a),ix(b)]),d] for a,b,d in pairs]
rows.append(['ESI','Percent Vegetation – NDVI','0.800','0.950','Removed (PV) in the previous revision'])
ch=ss['corrHI']; KH=ch['keys']; PH=np.array(ch['pearson']); SH=np.array(ch['spearman'])
nm={'DEM':'Elevation','Slope':'Slope','Aspect':'Aspect','TWI':'TWI','DistRiver':'Distance to river'}
for a in range(5):
    for b in range(a+1,5): rows.append(['HI',f'{nm[KH[a]]} – {nm[KH[b]]} (scores)',f(PH[a,b]),f(SH[a,b]),'Retained'])
cv=ss['corrVI']; PV=np.array(cv['pearson']); SV=np.array(cv['spearman']); nv=['Population density','Household density','Distance to health facilities']
for a in range(3):
    for b in range(a+1,3): rows.append(['VI',f'{nv[a]} – {nv[b]} (block level, n = 20)',f(PV[a,b]),f(SV[a,b]),'Retained'])
add('S14','Predictor redundancy screening across the ESI, HI, and VI domains.',['Domain','Pair','Pearson r','Spearman ρ','Decision'],rows,'ESI and HI correlations are pixel-level (random sample of 200,000 district pixels); ESI values use raw variables, HI values use 1–5 scores. Exact collinearity (|r| = 1.000) led to removal of one variable of each pair.')
eta=ss['eta2']
add('S14a','Association of LULC class with continuous ESI predictors (eta-squared, correlation ratio).',['Continuous variable','Eta-squared','Eta'],[[k.replace('Rain','Rainfall'),f(v),f(np.sqrt(v))] for k,v in sorted(eta.items(),key=lambda t:-t[1])],'LULC class codes follow the Google Earth Engine classification: 1 = water, 2 = built-up, 3 = agriculture, 4 = vegetation, 5 = open space; suitability scores were then assigned as in Table S1a.')
CM=[[224,2,15,17,28],[0,246,60,2,0],[6,61,210,18,2],[12,7,15,238,26],[27,1,2,15,264]]
CL=['Water','Built-up','Agriculture','Vegetation','Open space']
rows=[]
for i,r in enumerate(CM): rows.append([CL[i]]+[str(x) for x in r]+[str(sum(r)),f'{r[i]/sum(r)*100:.2f}%'])
ct=[sum(CM[i][j] for i in range(5)) for j in range(5)]
rows.append(['Column total']+[str(x) for x in ct]+['1,498','–'])
rows.append(['User’s accuracy']+[f'{CM[j][j]/ct[j]*100:.2f}%' for j in range(5)]+['–','–'])
add('S15','Confusion matrix and accuracy assessment of the Land Use/Land Cover classification (independent 30% hold-out sample, n = 1,498 pixels; rows = reference, columns = classified).',
 ['Reference \\ Classified']+CL+['Row total','Producer’s accuracy'],rows,
 'Overall accuracy = 78.91% (1,182 of 1,498 pixels correctly classified); kappa coefficient = 0.736 (substantial agreement). Matrix exported directly from the Random Forest classification output (Google Earth Engine errorMatrix); the previous version of this table contained transcription errors in the cell counts, but the reported accuracy statistics were correct and are unchanged.')
add('S16','Sensitivity of block rankings and spatial concordance to the thematic (ESI/HI/VI) weights.',['Scenario','W(ESI)','W(HI)','W(VI)','Spearman ρ vs baseline ranking','Top-5 blocks retained','Pearson r with incidence','Spearman ρ with incidence'],
 [[r[0],f'{r[1]:.3f}',f'{r[2]:.3f}',f'{r[3]:.3f}',f'{r[4]:.3f}',r[5],f'{r[6]:.3f}',f'{r[7]:.3f}'] for r in S16],
 '±20% scenarios change one thematic weight by 20% and renormalize the three weights to sum to one. The 8-criterion scenario retains relative humidity and NDMI with the original eight-criterion AHP weights. The transmission-season scenario replaces annual rainfall with the June–October 2025 IMD total (220–904 mm). Incidence uses WorldPop 2025 denominators (n = 20).')
mx={'LST':'LST','Rain':'Rainfall','NDVI':'NDVI','MNDWI':'MNDWI','NDBI':'NDBI','LULC':'LULC','DEM':'Elevation','Slope':'Slope','Aspect':'Aspect','TWI':'TWI','DistRiver':'Distance to river','Pop':'Population density','HH':'Household density','HF':'Distance to health facilities'}
add('S17','Criterion-level sensitivity: effect of ±10% perturbation of each criterion weight (renormalized within its index) on block-level DRI.',['Index','Criterion','Weight','Mean DRI change −10% (%)','ρ vs baseline (−10%)','Top-5 retained (−10%)','Mean DRI change +10% (%)','ρ vs baseline (+10%)','Top-5 retained (+10%)'],
 [[r[0],mx[r[1]],f'{r[2]:.3f}',f(r[3]),f(r[4]),f'{r[5]}/5',f(r[6]),f(r[7]),f'{r[8]}/5'] for r in ss['S17']],'Supersedes the previous Table S23, whose weights did not correspond to the reported AHP weights.')
add('S18','Spatial data sources, resolution, and acquisition details.',['Variable','Type','Data source','Spatial / temporal resolution','Period'],
 [['LST','Environmental','Landsat-8/9 TIRS (Collection 2 Level-2)','30 m / annual mean composite','2025'],['Rainfall','Climatic','India Meteorological Department (IMD) high-resolution daily gridded rainfall (Pai et al., 2014)','0.25° × 0.25° (~25 km) / daily, summed to annual total (mm)','2025'],['NDVI','Environmental','Landsat-8/9 OLI (bands 4, 5)','30 m / annual mean','2025'],['MNDWI','Environmental','Landsat-8/9 OLI (bands 3, 6)','30 m / annual mean','2025'],['NDBI','Environmental','Landsat-8/9 OLI (bands 5, 6)','30 m / annual mean','2025'],['LULC','Environmental','Landsat-8/9; Random Forest; GLC-FCS30D reference','30 m / post-monsoon composite','2025'],
  ['Elevation, slope, aspect, TWI','Topographic','Copernicus Global DEM GLO-30, distributed by OpenTopography (doi:10.5069/G9028PQB)','30 m / static','2021 release'],['Distance to river','Hydrological','OpenStreetMap','Vector → 30 m grid','2025 extraction'],['Distance to health facilities','Accessibility','OpenStreetMap / District Health Department','Vector → 30 m grid','2025 extraction'],
  ['Population','Socio-demographic','WorldPop Global2 constrained estimates of total number of people per grid square, R2025A version v1 (Bondarenko et al., 2025; doi:10.5258/SOTON/WP00839). Random Forest-based dasymetric redistribution; WGS84; people per pixel; alpha release','3 arc-seconds (~100 m at the equator), summed to block','2025'],['Household density','Socio-demographic','Census of India','Block level','2011'],['Dengue cases','Epidemiological','District Health Surveillance System (IDSP), Gorakhpur','Block level, laboratory-confirmed','Jan–Dec 2025'],['Relative humidity, NDMI (screened out)','—','ERA5-Land; Landsat-8/9','—','2025'],['Rainfall, initial layer (replaced)','—','ERA5-Land (identical to relative humidity layer, r = 1.000)','—','2025']])
s19=ss['S19']
rows=[['LST','°C']+[f(x,2) for x in s19['LST']],['Rainfall (2025 annual total, IMD)','mm']+[f(x,1) for x in s19['Rain']],['NDVI','—']+[f(x,2) for x in s19['NDVI']],['MNDWI','—']+[f(x,2) for x in s19['MNDWI']],['NDBI','—']+[f(x,2) for x in s19['NDBI']],
      ['Elevation','m']+[f(x,2) for x in s19['DEM']],['Slope','°']+[f(x,2) for x in s19['Slope']],['Aspect','°']+[f(x,2) for x in s19['Aspect'][:2]]+['—','—'],['TWI','—']+[f(x,2) for x in s19['TWI']],
      ['Population density 2025 (blocks)','persons/km²',f'{min(popj["dens"]):,.0f}',f'{max(popj["dens"]):,.0f}',f'{np.mean(popj["dens"]):,.0f}',f'{np.std(popj["dens"],ddof=1):,.0f}'],['Household density (blocks)','households/km²',f(hh.min(),2),f(hh.max(),2),f(hh.mean(),2),f(hh.std(ddof=1),2)],
      ['Relative humidity (screened out)','%']+[f(x,2) for x in s19['RH']],['NDMI (screened out)','—']+[f(x,2) for x in s19['NDMI']]]
add('S19','Summary statistics of predictor variables within Gorakhpur district (30 m pixels unless stated).',['Variable','Unit','Min','Max','Mean','SD'],rows,'Aspect is circular; its arithmetic mean is not meaningful and is not reported.')
rows=[[i+1,names[i],f(T6['DRI'][i]),int(cases[i]),f'{wp[i]:,.0f}',f(inc[i],2),f(est[i],2),f(inc[i]-est[i],2)] for i in range(20)]
rows.append(['','Total','',int(cases.sum()),f'{wp.sum():,.0f}',f(cases.sum()/wp.sum()*1e5,2),'',''])
add('S20','Block-level dengue cases, 2025 population, observed and regression-estimated incidence (per 100,000).',['S. No','Block','Mean DRI','Cases 2025','Population 2025 (WorldPop)','Observed incidence','Estimated incidence','Residual'],rows,
 f'OLS: incidence = {f(b0)} + {f(b1)} × mean DRI (n = 20). Case counts from the 2025 block-wise line list (225 cases); the single case reported under "Gorakhpur Urban" was assigned to Chargawan, which contains the city; Derwa, Karauta and Ragar Ganj reported no cases; Bharohiya had no cases recorded in the line list and is recorded as 0 (sensitivity analysis excluding Bharohiya in Table S23).')
z=ss['zonal']
add('S21','Zonal statistics of the DRI raster by block (30 m pixels).',['Block','Pixels','Min','Max','Mean','Median','SD'],[[names[i]]+[f'{z["DRI"][i][0]:,}']+[f(x) for x in z['DRI'][i][1:]] for i in range(20)])
rows=[[names[i],int(cases[i]),f'{cen[i]:,.0f}' if cen[i]>0 else 'missing',f'{wp[i]:,.0f}',f(cases[i]/cen[i]*1e5,2) if cen[i]>0 else '—',f(inc[i],2),f'{area[i]:.1f}',f'{wp[i]/area[i]:,.0f}'] for i in range(20)]
add('S22','Comparison of Census 2011 and WorldPop 2025 denominators and resulting incidence (per 100,000).',['Block','Cases 2025','Population, Census 2011 (shapefile)','Population, WorldPop 2025','Incidence (Census)','Incidence (WorldPop)','Area (km²)','Population density 2025'],rows,
 'The Census figure for Chargawan (208,230) refers to the rural block only, whereas the block polygon (237.9 km²) contains Gorakhpur city (WorldPop 1,935,207). The Census population for Bharohiya was missing (0) in the shapefile attribute table, whose area and density fields had been copied from Jungle Kaudia.')
def srow(lbl,k):
    o=ALL[k]; nb=o['nb']
    return [lbl,o['n'],f(o['r']),f(o['p']),f'{f(o["boot_r_CI"][0],2)} to {f(o["boot_r_CI"][1],2)}',f(o['rho']),f(o['p_rho']),f(o['tau']),f(o['R2']),f(o['RMSE']),f(o['MAE']),f'{f(o["SW_e"][0])} ({f(o["SW_e"][1])})',f'{f(o["BP"][0],2)} ({f(o["BP"][1])})',f'{o["cook_max"][0]} ({o["cook_max"][1]:.2f})',f'{nb["IRR_per_0p1"]:.2f} ({nb["IRR_lo"]:.2f}–{nb["IRR_hi"]:.2f}); p = {nb["nb_p"]:.3f}']
add('S23','Spatial concordance statistics under the primary analysis and sensitivity analyses.',['Analysis set','n','Pearson r','p','Bootstrap 95% CI','Spearman ρ','p','Kendall τ','R²','RMSE','MAE','Shapiro–Wilk residuals W (p)','Breusch–Pagan χ² (p)','Max Cook’s D','NB IRR per 0.1 DRI (95% CI)'],
 [srow('Primary: WorldPop 2025 denominators, all blocks','WP_all20'),srow('WorldPop, excluding Chargawan','WP_excl_Chargawan(n19)'),srow('WorldPop, excluding Bharohiya (no reported cases)','WP_excl_Bharohiya(n19)'),srow('Census 2011 denominators, excluding Bharohiya','CEN_excl_Bharohiya(n19)'),srow('Census 2011, excluding Bharohiya and Chargawan','CEN_excl_Bharohiya_Chargawan(n18)')],
 f'Poisson dispersion ratio (primary analysis) = {ALL["WP_all20"]["nb"]["poisson_disp"]:.2f}. The apparently strong Census-based correlation is driven entirely by Chargawan (Cook’s D = 6.08), whose Census denominator excludes Gorakhpur city.',None)
rows=[]
for i in range(20): rows.append([names[i]]+[f(z[k][i][3]) for k in ['ESI','HI','VI']]+[f(z[k][i][1])+'–'+f(z[k][i][2]) for k in ['ESI','HI','VI']])
add('S24','Zonal statistics of the ESI, HI, and VI rasters by block (1–5 scale).',['Block','ESI mean','HI mean','VI mean','ESI range','HI range','VI range'],rows)
Kn=[LBL.get(k,k) for k in K]
rows=[[Kn[a]]+[f(P[a,b]) if b<a else (f(Sp[a,b]) if b>a else '1') for b in range(len(K))] for a in range(len(K))]
add('S25','Pearson (lower triangle) and Spearman (upper triangle) correlation matrix of candidate ESI predictors (pixel level).',['Variable']+Kn,rows,'Random sample of 200,000 district pixels. Relative humidity, NDMI, and the initial ERA5-Land rainfall layer are shown to document their exclusion or replacement.')
rows=[[nv[a]]+[f(PV[a,b]) if b<a else (f(SV[a,b]) if b>a else '1') for b in range(3)] for a in range(3)]
add('S26','Pearson (lower) and Spearman (upper) correlations among vulnerability predictors (block level, n = 20).',['Variable']+nv,rows,'Distance to health facilities is summarized as the block mean of the 1–5 distance-band score.')
Hn=[nm[k] for k in KH]
rows=[[Hn[a]]+[f(PH[a,b]) if b<a else (f(SH[a,b]) if b>a else '1') for b in range(5)] for a in range(5)]
rr=np.array(ss['corrHI_raw']['pearson'])
add('S27','Pearson (lower) and Spearman (upper) correlations among hazard scores (pixel level).',['Variable']+Hn,rows,f'Raw-variable Pearson correlations: elevation–slope {f(rr[0,1],2)}, elevation–TWI {f(rr[0,2],2)}, slope–TWI {f(rr[1,2],2)}.')
rows=[]
lab={'DRI':'Block mean DRI (n = 20)','Incidence WorldPop (20)':'Incidence, WorldPop (n = 20)','Incidence Census (19)':'Incidence, Census (n = 19)','ESI':'Block mean ESI','VI':'Block mean VI','HI':'Block mean HI'}
for wn in ['queen','knn4']:
    for k,l in lab.items():
        v=ALL[f'moran_{wn}_{k}']; rows.append([l,wn,f(v[0]),f(v[1]),f(v[2]),'',''])
    for k,l in [('WP_all20','OLS residuals, primary (n = 20)'),('WP_excl_Chargawan(n19)','OLS residuals, excl. Chargawan'),('CEN_excl_Bharohiya(n19)','OLS residuals, Census (n = 19)')]:
        v=ALL[f'resid_{wn}_{k}']; rows.append([l,wn,f(v[0]),'',f(v[1]),f'{v[2]:.2f} ({v[3]:.3f})',f'{v[4]:.2f} ({v[5]:.3f})'])
add('S28','Global Moran’s I and Lagrange multiplier (LM) tests for spatial dependence.',['Variable','Weights','Moran’s I','E[I]','Permutation p (9,999)','LM-error (p)','LM-lag (p)'],rows,
 'queen = queen contiguity with 60 m snapping tolerance, row-standardized; knn4 = four nearest block centroids, row-standardized. Because residual spatial dependence was not significant, spatial lag or error models were not required.')
cl=np.digitize(T6['DRI'],res['DRI']['breaks']); LB=['Very Low','Low','Moderate','High','Very High']
rows=[[LB[k],int((cl==k).sum()),', '.join(names[i] for i in range(20) if cl[i]==k),int(cases[cl==k].sum()),f'{wp[cl==k].sum():,.0f}',f(cases[cl==k].sum()/wp[cl==k].sum()*1e5,2),f'{cases[cl==k].sum()/cases.sum()*100:.1f}%'] for k in range(5)]
add('S29','Dengue cases and pooled incidence by DRI risk class of the block mean (2025).',['DRI class','Blocks','Block names','Cases','Population 2025','Pooled incidence /100,000','Share of cases'],rows,f'Kruskal–Wallis test of block incidence across classes: H = {stats.kruskal(*[inc[cl==k] for k in range(5) if (cl==k).sum()>0])[0]:.2f}, p = {stats.kruskal(*[inc[cl==k] for k in range(5) if (cl==k).sum()>0])[1]:.3f} (descriptive; very small groups).')
json.dump(T,open(W_+'supp/tables.json','w'),ensure_ascii=False,indent=0)
print(len(T),'tables')
