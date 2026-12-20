import numpy as np
# replaces the first rainfall layer (identical to RH) by IMD 2025; the old layer is kept as Rain_old. Run once only.
D=dict(np.load('../vars.npz')); rain=np.load('../rain_imd2025.npy')
if 'Rain_old' not in D: D['Rain_old']=D['Rain']
D['Rain']=rain
np.savez_compressed('../vars.npz',**D)
blk=np.load('../blk.npy'); v=rain[blk>0]; print('IMD district min %.2f max %.2f'%(np.nanmin(v),np.nanmax(v)),'nan in blocks',np.isnan(v).mean())
