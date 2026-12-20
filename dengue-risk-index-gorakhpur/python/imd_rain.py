import numpy as np, pickle
from scipy.io import netcdf_file
from scipy import ndimage
from gridlib import *
f=netcdf_file('../rain/RF25_ind2025_rfp25.nc','r',mmap=False)
lon=f.variables['LONGITUDE'][:].copy(); lat=f.variables['LATITUDE'][:].copy(); R=f.variables['RAINFALL'][:].copy().astype('float64')
R[R<=-998]=np.nan
ann=np.nansum(R,axis=0); ann[np.all(np.isnan(R),axis=0)]=np.nan
print('days',R.shape[0],'lon',lon[0],lon[-1],'lat',lat[0],lat[-1])
# district cells
i=(lat>=25.9)&(lat<=27.4); j=(lon>=82.8)&(lon<=84.0)
print('lat',lat[i]); print('lon',lon[j]); print(np.round(ann[np.ix_(i,j)],0))
# bilinear on target grid
X,Y=target_centres(); la,lo=utm_to_ll(X,Y)
r=(la-lat[0])/(lat[1]-lat[0]); c=(lo-lon[0])/(lon[1]-lon[0])
A=np.where(np.isnan(ann),0,ann); Mk=(~np.isnan(ann)).astype(float)
num=ndimage.map_coordinates(A,[r,c],order=1); den=ndimage.map_coordinates(Mk,[r,c],order=1)
rain=np.where(den>0.5,num/np.maximum(den,1e-9),np.nan).astype('float32')
blk=np.load('../blk.npy'); inb=blk>0
D=dict(np.load('../vars.npz'))
v=rain[inb]; print('IMD 2025 annual total in district: min %.0f max %.0f mean %.0f sd %.0f'%(np.nanmin(v),np.nanmax(v),np.nanmean(v),np.nanstd(v)))
m=inb&~np.isnan(rain)&~np.isnan(D['RH'])&~np.isnan(D['Rain'])
print('r(IMD, old rainfall layer)=%.3f  r(IMD, RH)=%.3f  r(old rain, RH)=%.4f'%(np.corrcoef(rain[m],D['Rain'][m])[0,1],np.corrcoef(rain[m],D['RH'][m])[0,1],np.corrcoef(D['Rain'][m],D['RH'][m])[0,1]))
np.save('../rain_imd2025.npy',rain)
