"""Extra behaviour features: direction of travel, speed-band profile, circling, regime switches, day/night."""
import pandas as pd, numpy as np
out=[]
bands=[0,0.5,1,2,3,4,5,6,8,10,12,30]
for f in ['train_pings.parquet','test_pings.parquet','unlabelled_pings.parquet']:
    p=pd.read_parquet(f,columns=['ship_id','ts','lat','lon','sog','cog','is_night','nav_status']).drop_duplicates(['ship_id','ts']).sort_values(['ship_id','ts']).reset_index(drop=True)
    if not f.startswith('train'):
        p['sog'] = p.sog / 0.82  # Bay of Bengal fleet sails ~18% slower: put speed bands on the Arabian Sea scale
    same=np.r_[False,p.ship_id.values[1:]==p.ship_id.values[:-1]]
    d=np.r_[0,(np.diff(p.cog.values)+180)%360-180]; d[~same]=0
    p['sdcog']=d
    mv=p.sog>3
    p['c']=np.where(mv,np.cos(np.radians(p.cog)),np.nan); p['s']=np.where(mv,np.sin(np.radians(p.cog)),np.nan)
    g=p.groupby('ship_id')
    F=pd.DataFrame({'cos_cog':g.c.mean(),'sin_cog':g.s.mean()})
    F['cog_R']=np.sqrt(F.cos_cog**2+F.sin_cog**2)
    first=g[['lat','lon']].first(); last=g[['lat','lon']].last()
    dl=last.lat-first.lat; dn=last.lon-first.lon; dd=np.sqrt(dl**2+dn**2)+1e-3
    F['dir_ns']=dl/dd; F['dir_ew']=dn/dd
    b=pd.cut(p.sog,bands,right=False,labels=False)
    H=pd.crosstab(p.ship_id,b,normalize='index'); H.columns=[f'band{int(c)}' for c in H.columns]
    F=F.join(H)
    # circling: rolling 8-ping sum of signed course change
    r=p.groupby('ship_id').sdcog.rolling(8,min_periods=4).sum().reset_index(level=0,drop=True)
    p['circ']=r.abs()
    F['circ_max']=p.groupby('ship_id').circ.max(); F['circ_q90']=p.groupby('ship_id').circ.quantile(.9)
    F['circ_n300']=p.assign(v=p.circ>300).groupby('ship_id').v.mean()
    F['sdcog_abs_sum_h']=p.assign(v=p.sdcog.abs()).groupby('ship_id').v.sum()/((g.ts.max()-g.ts.min())/3600+0.1)
    F['sdcog_net']=g.sdcog.sum().abs()/(p.assign(v=p.sdcog.abs()).groupby('ship_id').v.sum()+1)
    # regime switches slow<->fast
    st=np.where(p.sog<1.5,0,np.where(p.sog>4.5,2,1))
    sw=np.r_[False,st[1:]!=st[:-1]]&same
    p['sw']=sw
    F['regime_sw']=p.groupby('ship_id').sw.sum()/(g.size())
    # sog autocorr proxy: mean abs diff / std
    ds=np.r_[0,np.abs(np.diff(p.sog.values))]; ds[~same]=np.nan; p['ds']=ds
    F['sog_smooth']=p.groupby('ship_id').ds.mean()/(g.sog.std()+0.1)
    # day / night behaviour
    n=p[p.is_night==1].groupby('ship_id'); dday=p[p.is_night==0].groupby('ship_id')
    F['sog_night_minus_day']=n.sog.mean()-dday.sog.mean()
    F['slow_night']=n.sog.apply(lambda s:(s<1).mean())-dday.sog.apply(lambda s:(s<1).mean())
    F['nav7_night']=n.nav_status.apply(lambda s:(s==7).mean())
    out.append(F)
pd.concat(out).to_parquet('feat_extra2.parquet');print('ok')
