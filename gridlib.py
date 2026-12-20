import numpy as np, tifffile, struct, os
from scipy import ndimage
BASE='..'
def read_tif(path):
    with tifffile.TiffFile(path) as t:
        p=t.pages[0]
        if p.bitspersample==4:
            fh=t.filehandle; H,W=p.shape[:2]
            if p.is_tiled:
                th,tw=p.tilelength,p.tilewidth; nx=-(-W//tw); ny=-(-H//th)
                a=np.zeros((ny*th,nx*tw),np.uint8)
                for k,(o,n) in enumerate(zip(p.dataoffsets,p.databytecounts)):
                    fh.seek(o); raw=np.frombuffer(fh.read(n),np.uint8).reshape(th,tw//2)
                    tile=np.empty((th,tw),np.uint8); tile[:,0::2]=raw>>4; tile[:,1::2]=raw&15
                    ty,tx=divmod(k,nx); a[ty*th:(ty+1)*th,tx*tw:(tx+1)*tw]=tile
                a=a[:H,:W]
            else:
                rowb=(W+1)//2; buf=bytearray()
                for o,n in zip(p.dataoffsets,p.databytecounts):
                    fh.seek(o); buf+=fh.read(n)
                raw=np.frombuffer(bytes(buf),np.uint8)[:rowb*H].reshape(H,rowb)
                a=np.empty((H,rowb*2),np.uint8); a[:,0::2]=raw>>4; a[:,1::2]=raw&15; a=a[:,:W]
        else: a=p.asarray()
        nd=None
        for tg in p.tags.values():
            if tg.name=='GDAL_NODATA':
                try: nd=float(str(tg.value).strip('\x00'))
                except: pass
    return a, nd
def read_tfw(path):
    v=[float(x) for x in open(path).read().split()]
    return v  # A,D,B,E,C,F ; C,F = centre of UL pixel
def valid_mask(a,nd,path):
    m=np.isfinite(a) if a.dtype.kind=='f' else np.ones(a.shape,bool)
    if nd is not None and np.isfinite(nd): m&=(a!=nd)
    if a.dtype.kind=='f': m&=(a>-1e30)&(a<1e30)
    if a.dtype==np.uint8: m&=(a!=0) if nd==0 else True
    return m
# ---- UTM 44N inverse (WGS84) ----
def utm_to_ll(E,N,zone=44):
    a=6378137.0; f=1/298.257223563; k0=0.9996
    e2=f*(2-f); ep2=e2/(1-e2)
    x=E-500000.0; y=N
    M=y/k0; mu=M/(a*(1-e2/4-3*e2**2/64-5*e2**3/256))
    e1=(1-np.sqrt(1-e2))/(1+np.sqrt(1-e2))
    phi1=mu+(3*e1/2-27*e1**3/32)*np.sin(2*mu)+(21*e1**2/16-55*e1**4/32)*np.sin(4*mu)+(151*e1**3/96)*np.sin(6*mu)+(1097*e1**4/512)*np.sin(8*mu)
    C1=ep2*np.cos(phi1)**2; T1=np.tan(phi1)**2; N1=a/np.sqrt(1-e2*np.sin(phi1)**2)
    R1=a*(1-e2)/(1-e2*np.sin(phi1)**2)**1.5; D=x/(N1*k0)
    lat=phi1-(N1*np.tan(phi1)/R1)*(D**2/2-(5+3*T1+10*C1-4*C1**2-9*ep2)*D**4/24+(61+90*T1+298*C1+45*T1**2-252*ep2-3*C1**2)*D**6/720)
    lon=(D-(1+2*T1+C1)*D**3/6+(5-2*C1+28*T1-3*C1**2+8*ep2+24*T1**2)*D**5/120)/np.cos(phi1)
    lon0=np.radians((zone-1)*6-180+3)
    return np.degrees(lat), np.degrees(lon0+lon)
# target grid = HI.tif grid
TG=read_tfw(f'{BASE}/dri/HI.tfw'); TNX,TNY=2017,3283
def target_centres():
    cols=np.arange(TNX); rows=np.arange(TNY)
    X=TG[4]+cols*TG[0]; Y=TG[5]+rows*TG[3]
    return np.meshgrid(X,Y)
def resample(path, order):
    a,nd=read_tif(path); t=read_tfw(os.path.splitext(path)[0]+'.tfw')
    m=valid_mask(a,nd,path)
    X,Y=target_centres()
    if abs(t[0])<1:  # geographic
        lat,lon=utm_to_ll(X,Y); px,py=lon,lat
    else: px,py=X,Y
    c=(px-t[4])/t[0]; r=(py-t[5])/t[3]
    af=np.where(m,a,0).astype('float64'); mf=m.astype('float64')
    if order==0:
        v=ndimage.map_coordinates(af,[r,c],order=0,mode='constant',cval=np.nan)
        mm=ndimage.map_coordinates(mf,[r,c],order=0,mode='constant',cval=0)
        v[mm<0.5]=np.nan
    else:
        num=ndimage.map_coordinates(af,[r,c],order=1,mode='constant',cval=0)
        den=ndimage.map_coordinates(mf,[r,c],order=1,mode='constant',cval=0)
        v=np.where(den>0.5,num/np.maximum(den,1e-9),np.nan)
    return v.astype('float32')
# ---- shapefile ----
def read_shp(path):
    b=open(path,'rb').read(); pos=100; polys=[]
    while pos<len(b):
        rn,cl=struct.unpack('>2i',b[pos:pos+8]); pos+=8; rec=b[pos:pos+cl*2]; pos+=cl*2
        st=struct.unpack('<i',rec[:4])[0]
        if st in (5,15,25):
            npart,npt=struct.unpack('<2i',rec[36:44]); parts=struct.unpack(f'<{npart}i',rec[44:44+4*npart])
            o=44+4*npart; pts=np.frombuffer(rec[o:o+16*npt],dtype='<f8').reshape(-1,2)
            rings=[pts[parts[i]:(parts[i+1] if i+1<npart else npt)] for i in range(npart)]
            polys.append(rings)
        else: polys.append(None)
    return polys
def read_dbf(path):
    b=open(path,'rb').read(); n,hl,rl=struct.unpack('<xxxxIHH',b[:12]); fields=[]; p=32
    while b[p]!=0x0D:
        name=b[p:p+11].split(b'\x00')[0].decode(); typ=chr(b[p+11]); ln=b[p+16]; fields.append((name,typ,ln)); p+=32
    rows=[]; p=hl
    for i in range(n):
        rec=b[p+1:p+rl]; p+=rl; o=0; row={}
        for name,typ,ln in fields:
            s=rec[o:o+ln].decode('latin1').strip(); o+=ln
            if typ in 'NF':
                try: s=float(s)
                except: s=None
            row[name]=s
        rows.append(row)
    return fields,rows
