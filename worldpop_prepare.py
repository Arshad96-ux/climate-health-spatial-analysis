import numpy as np, pickle, openpyxl
names,R=pickle.load(open('../blkinfo.pkl','rb')); blk=np.load('../blk.npy')
wb=openpyxl.load_workbook('../gorakhpur_block_wise_population.xlsx'); ws=wb.active   # block totals of WorldPop R2025A (2025)
rows=list(ws.iter_rows(values_only=True)); hdr=rows[0]; d={r[8]:dict(zip(hdr,r)) for r in rows[1:]}   # column 9 = block name
wp=np.array([d[n]['Total_Population'] for n in names]); area=np.array([(blk==i+1).sum()*900/1e6 for i in range(20)])
print('WorldPop district total %.0f'%wp.sum())
pickle.dump(dict(wp=wp,area=area),open('../worldpop.pkl','wb'))
