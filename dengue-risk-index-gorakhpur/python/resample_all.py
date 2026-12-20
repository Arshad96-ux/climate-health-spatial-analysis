from gridlib import *
V='../All Variable/'
spec={'LST':('LST.tif',1),'RH':('RH.tif',1),'Rain':('rainfall.tif',1),'NDVI':('ndvi.tif',1),'NDMI':('ndmi.tif',1),
 'MNDWI':('mndwi.tif',1),'NDBI':('ndbi.tif',1),'LULC':('LULC.tif',0),'DEM':('DEM.tif',1),'Slope':('Slope.tif',1),
 'Aspect':('Aspect.tif',0),'TWI':('TWI.tif',1),'DistRiver':('Diatance frm River.tif',0),'Pop':('Population.tif',0),
 'HH':('HH_density.tif',0),'HF':('Health Facility.tif',0)}
out={}
for k,(f,o) in spec.items():
    out[k]=resample(V+f,o); v=out[k]; print(k, np.nanmin(v), np.nanmax(v), np.isnan(v).mean().round(3))
for k,f in [('ESI_cls','../dri/evs.tif'),('HI_cls','../dri/HI.tif'),('VI_cls','../dri/VI.tif')]:
    out[k]=resample(f,0); print(k,np.nanmin(out[k]),np.nanmax(out[k]))
np.savez_compressed('../vars.npz',**out)
