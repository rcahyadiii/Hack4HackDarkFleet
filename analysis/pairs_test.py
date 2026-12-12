import pandas as pd, numpy as np, sys
sys.argv=['x']; exec(open('src/pairs.py').read().split("cols=")[0])
lab=pd.read_csv('train_labels.csv').set_index('ship_id').label
tr=pd.read_parquet('train_pings.parquet',columns=['ship_id','ts','lat','lon','sog']).drop_duplicates(['ship_id','ts'])
for bs,cell,rad in [(3600,0.05,5),(3600,0.1,10)]:
    a=pairs(tr,bs,cell,rad); s=a[a.nb>=2].groupby('a').nb.max()
    L=lab.to_frame(); L['has']=L.index.isin(s.index); print(bs,rad); print(L.groupby('label').has.mean().round(3).to_string())
