import pandas as pd, numpy as np, darkfleet_features as dff
def pairs(p, bin_s=900, cell=0.02, rad_km=1.5):
    b = p[['ship_id','ts','lat','lon','sog']].copy(); b['tb']=b.ts//bin_s
    b = b.groupby(['ship_id','tb']).agg(lat=('lat','mean'),lon=('lon','mean'),sog=('sog','mean')).reset_index()
    b['cx']=np.floor(b.lon/cell).astype(int); b['cy']=np.floor(b.lat/cell).astype(int)
    cat=b.ship_id.astype('category'); b['sid']=cat.cat.codes; cats=cat.cat.categories
    base=b[['sid','tb','cx','cy','lat','lon','sog']]; out=[]
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            o=base.copy(); o['cx']+=dx; o['cy']+=dy
            m=base.merge(o,on=['tb','cx','cy'],suffixes=('','_o')); m=m[m.sid<m.sid_o]
            m['d']=dff.hav(m.lat.values,m.lon.values,m.lat_o.values,m.lon_o.values)
            m=m[m.d<rad_km]; m['slow']=((m.sog<2)&(m.sog_o<2)).astype(int)
            out.append(m[['sid','sid_o','tb','slow']])
    e=pd.concat(out).drop_duplicates(['sid','sid_o','tb'])
    pr=e.groupby(['sid','sid_o']).agg(nb=('tb','size'),slow=('slow','sum')).reset_index()
    pr['a']=cats[pr.sid.values]; pr['b']=cats[pr.sid_o.values]
    pr=pr[['a','b','nb','slow']]
    return pd.concat([pr, pr.rename(columns={'a':'b','b':'a'})],ignore_index=True)
cols=['ship_id','ts','lat','lon','sog']
tr=pd.read_parquet('train_pings.parquet',columns=cols).drop_duplicates(['ship_id','ts'])
pairs(tr).to_parquet('pairs_as.parquet')
bb=pd.concat([pd.read_parquet(f,columns=cols) for f in ['test_pings.parquet','unlabelled_pings.parquet']]).drop_duplicates(['ship_id','ts'])
pairs(bb).to_parquet('pairs_bb.parquet'); print('done')
