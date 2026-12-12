import pandas as pd, numpy as np
out=[]
for f in ['train_pings.parquet','test_pings.parquet','unlabelled_pings.parquet']:
    p=pd.read_parquet(f,columns=['ship_id','ts','lat','lon','sog','dist_shore_km','depth_m','receiver','rssi','nav_status'])
    dup=p.groupby('ship_id').size()
    p=p.drop_duplicates(['ship_id','ts'])
    p['land']=(p.dist_shore_km<=0.01)
    p['land_mov']=p.land&(p.sog>3)
    p['shallow']=(p.depth_m<=5)
    lon0=60 if f.startswith('train') else 80
    p['outgrid']=~((p.lat>=8)&(p.lat<24)&(p.lon>=lon0)&(p.lon<lon0+14))
    # rssi residual: terrestrial rssi should weaken with distance from shore
    T=p[p.receiver=='T']
    g=p.groupby('ship_id')
    F=pd.DataFrame({'land':g.land.mean(),'land_mov':g.land_mov.mean(),'shallow':g.shallow.mean(),'outgrid':g.outgrid.mean(),
                    'dup_rate':dup/ g.size()})
    F['T_rssi_shore']=T.assign(r=T.rssi+0.2*T.dist_shore_km).groupby('ship_id').r.mean()
    F['T_shore_max']=T.groupby('ship_id').dist_shore_km.max()
    # first/last land segments: run length of land pings
    out.append(F)
pd.concat(out).to_parquet('feat_extra.parquet');print('ok')
