from gridlib import *
import cv2, pickle
P=read_shp('../blocks/ALL_B.shp'); f,R=read_dbf('../blocks/ALL_B.dbf')
names=[r['Field2'] for r in R]
def sarea(r): x,y=r[:,0],r[:,1]; return 0.5*np.sum(x[:-1]*y[1:]-x[1:]*y[:-1])
for n,p in zip(names,P):
    if len(p)>1: print(n,[round(sarea(r)/1e6,2) for r in p])
blk=np.zeros((TNY,TNX),np.uint8)
for i,p in enumerate(P):
    m=np.zeros((TNY,TNX),np.uint8)
    for r in p:
        c=(r[:,0]-TG[4])/TG[0]; rr=(r[:,1]-TG[5])/TG[3]
        pts=np.round(np.c_[c,rr]*16).astype(np.int32)
        val=1 if sarea(r)<0 else 0   # shapefile: outer ring clockwise => negative signed area
        cv2.fillPoly(m,[pts],val,lineType=cv2.LINE_8,shift=4)
    blk[(m==1)&(blk==0)]=i+1
print('pixels/block:',{names[i]:int((blk==i+1).sum()) for i in range(20)})
print('area km2', {names[i]:round((blk==i+1).sum()*900/1e6,1) for i in range(20)})
print('total km2',(blk>0).sum()*900/1e6)
np.save('../blk.npy',blk); pickle.dump((names,R),open('../blkinfo.pkl','wb'))
