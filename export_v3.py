import numpy as np, pickle, tifffile, json
from scipy import stats
IDX=dict(np.load('../indices_v3.npz')); blk=np.load('../blk.npy'); cls=np.load('../dri_class_v3.npy'); S=pickle.load(open('../scores_v3.pkl','rb'))
TIE=(0.0,0.0,0.0,706420.5238105675,3000984.538298259,0.0)
def wtif(path,a,nod):
    tags=[(33550,'d',3,(30.0,30.0,0.0),False),(33922,'d',6,TIE,False),
          (34735,'H',16,(1,1,0,3,1024,0,1,1,1025,0,1,1,3072,0,1,32644),False),(42113,'s',0,str(nod),False)]
    tifffile.imwrite(path,a,extratags=tags,compression='deflate',tile=(256,256))
out='../out/rasters/'
inb=blk>0
for k,fn in [('ESI','ESI_6var_revised'),('HI','HI_revised_circularAspect'),('VI','VI_WorldPop2025'),('DRI','DRI_revised_WorldPop2025')]:
    a=IDX[k].copy(); a[~inb]=-9999; a[np.isnan(a)]=-9999; wtif(out+fn+'.tif',a.astype('float32'),-9999)
c=np.nan_to_num(cls,nan=0).astype('uint8'); c[~inb]=0; wtif(out+'DRI_revised_WorldPop2025_Jenks5class.tif',c,0)
b=blk.astype('uint8'); wtif(out+'block_id_raster.tif',b,0)
for k in ['LULC','DistRiver','Aspect']:
    a=np.nan_to_num(S[k],nan=0).astype('uint8'); a[~inb]=0; wtif(out+f'score_{k}_1to5.tif',a,0)
# readback check
r=tifffile.imread(out+'DRI_revised_WorldPop2025.tif'); print(r.shape,r.dtype,np.nanmax(np.where(r>-9999,r,np.nan)))
