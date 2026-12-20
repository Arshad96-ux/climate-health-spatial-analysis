import numpy as np, pickle, json
names,R=pickle.load(open('../blkinfo.pkl','rb'))
c25={'Chargawan':109,'Bansgaon':17,'Jungle Kaudia':13,'Khajni':9,'Pipraich':11,'Khorabar':9,'Bhathat':12,'Barhalganj':10,'Piprauli':4,'Campierganj':8,'Gola':4,'Sahjanwa':3,'Gagaha':4,'Sardarnagar':0,'Belghat':3,'Kauriram':2,'Brahmpur':3,'Pali':2,'Uruwa':1}
cases=np.array([c25.get(n,0) for n in names],float); cases[names.index('Chargawan')]+=1  # Gorakhpur Urban case -> Chargawan polygon
print('total mapped',cases.sum()); json.dump(dict(zip(names,cases.tolist())),open('../cases2025.json','w'),indent=0)
