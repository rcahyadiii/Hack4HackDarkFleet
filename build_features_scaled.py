import sys, time, pandas as pd, numpy as np
import darkfleet_features as dff
t=time.time()
vt = pd.read_csv('vessels.csv').set_index('ship_id').vessel_type
small = len(sys.argv)>1
def ld(n):
    p,_=dff.load(n)
    if n!='train_pings.parquet':
        p['sog']=p['sog']/0.82
    if small:
        ids=p.ship_id.unique()[:1500]; p=p[p.ship_id.isin(ids)]
    return p
if not small or True:
    te=ld('test_pings.parquet'); un=ld('unlabelled_pings.parquet')
    Fb=dff.build([('test',te),('unl',un)],'BB',vt)
    Fb['is_test']=Fb.index.isin(te.ship_id.unique()).astype(int)
    Fb.to_parquet('feat_bb_scaled.parquet'); print('BB',Fb.shape,time.time()-t,flush=True)
    del te,un
import sys as _s; _s.exit(0)
tr=ld('train_pings.parquet')
Fa=dff.build([('train',tr)],'AS',vt)
Fa.to_parquet('feat_as%s.parquet'%('_small' if small else '')); print('AS',Fa.shape,time.time()-t)
