"""Extra features v3: survey-line geometry, distance to protected zones, ship-level licence detail."""
import pandas as pd, numpy as np
zones = pd.read_csv('protected_zones.csv')
zc = zones.groupby(['zone_id', 'region']).agg(lat=('lat', 'mean'), lon=('lon', 'mean')).reset_index()
zr = zones.merge(zc, on='zone_id', suffixes=('', '_c'))
zc['rad'] = zr.assign(r=np.sqrt((zr.lat - zr.lat_c) ** 2 + (zr.lon - zr.lon_c) ** 2)).groupby('zone_id').r.mean().values
lic = pd.read_csv('licences.csv')
lic['f'] = pd.to_datetime(lic.valid_from).astype('int64') // 10**9
lic['t'] = pd.to_datetime(lic.valid_to).astype('int64') // 10**9 + 86400
out = []
for f, region in [('train_pings.parquet', 'AS'), ('test_pings.parquet', 'BB'), ('unlabelled_pings.parquet', 'BB')]:
    p = pd.read_parquet(f, columns=['ship_id', 'ts', 'lat', 'lon', 'sog', 'cog', 'nav_status']).drop_duplicates(['ship_id', 'ts']).sort_values(['ship_id', 'ts']).reset_index(drop=True)
    sid = p.ship_id.values
    mv = p.sog > 1.5
    th = np.radians(p.cog)
    p['c2'] = np.where(mv, np.cos(2 * th), np.nan); p['s2'] = np.where(mv, np.sin(2 * th), np.nan)
    g = p.groupby('ship_id')
    F = pd.DataFrame({'c2': g.c2.mean(), 's2': g.s2.mean()})
    F['axial_R'] = np.sqrt(F.c2 ** 2 + F.s2 ** 2); F = F.drop(columns=['c2', 's2'])
    # U-turns: course 4 pings ahead differs by >150 deg (same ship)
    k = 4
    same_k = np.r_[sid[k:] == sid[:-k], np.zeros(k, bool)]
    cog_k = np.r_[p.cog.values[k:], np.full(k, np.nan)]
    d = np.abs((cog_k - p.cog.values + 180) % 360 - 180)
    ut = (d > 150) & same_k & mv.values
    rise = ut & ~np.r_[False, ut[:-1]]
    p['uturn'] = rise
    hours = (g.ts.max() - g.ts.min()) / 3600 + 0.5
    F['uturn_per_h'] = p.groupby('ship_id').uturn.sum() / hours
    F['uturn_n'] = p.groupby('ship_id').uturn.sum()
    # straight legs while moving
    same1 = np.r_[False, sid[1:] == sid[:-1]]
    dc = np.r_[0, (np.diff(p.cog.values) + 180) % 360 - 180]; dc[~same1] = 0
    p['dc'] = dc
    roll = p.groupby('ship_id').dc.rolling(6, min_periods=6).apply(lambda a: np.abs(a).sum(), raw=True).reset_index(level=0, drop=True)
    p['straight_leg'] = (roll < 20) & mv
    F['straight_leg'] = p.groupby('ship_id').straight_leg.mean()
    # protected zones: distance to nearest zone centre in units of zone radius
    zz = zc[zc.region == region]
    dz = np.min(np.stack([np.sqrt((p.lat - r.lat) ** 2 + (p.lon - r.lon) ** 2) / r.rad for _, r in zz.iterrows()]), 0)
    p['dz'] = dz
    fish = ((p.sog >= 1) & (p.sog <= 6)) | (p.nav_status == 7)
    F['zone_dmin'] = p.groupby('ship_id').dz.min()
    F['zone_in1'] = p.assign(v=dz < 1.0).groupby('ship_id').v.mean()
    F['zone_in15_fish'] = p.assign(v=(dz < 1.5) & fish).groupby('ship_id').v.mean()
    F['zone_in2'] = p.assign(v=dz < 2.0).groupby('ship_id').v.mean()
    # ship-level licence detail
    tmid = g.ts.median()
    L = lic.merge(tmid.rename('tm').reset_index(), on='ship_id')
    L['valid_now'] = (L.tm >= L.f) & (L.tm <= L.t)
    L['in_region'] = L.sector_id.str.startswith(region)
    G = L.groupby('ship_id')
    F['lic_n'] = G.size()
    F['lic_n_valid_now'] = G.valid_now.sum()
    F['lic_n_region'] = G.in_region.sum()
    F['lic_days_to_expiry'] = (L[L.in_region].groupby('ship_id').t.max() - tmid) / 86400
    F['lic_days_since_start'] = (tmid - L[L.in_region].groupby('ship_id').f.min()) / 86400
    for gear in ['trawl', 'longline', 'purse_seine']:
        F[f'licnow_{gear}'] = L[L.valid_now & L.in_region & (L.gear == gear)].groupby('ship_id').size()
        F[f'licany_{gear}'] = L[(L.gear == gear)].groupby('ship_id').size()
    # fishing pings in sectors licensed at any date (sector coverage regardless of date)
    lon0 = 60 if region == 'AS' else 80
    sec = region + np.floor((p.lat - 8) / 2).astype(int).astype(str) + '-' + np.floor((p.lon - lon0) / 2).astype(int).astype(str)
    p['sector'] = sec
    ls = set(zip(lic.ship_id, lic.sector_id))
    p['sec_lic_anydate'] = [(a, b) in ls for a, b in zip(p.ship_id.values, p.sector.values)]
    F['fish_sec_lic_anydate'] = p[fish].groupby('ship_id').sec_lic_anydate.mean()
    F['n_fish_sectors'] = p[fish].groupby('ship_id').sector.nunique()
    out.append(F)
R = pd.concat(out)
for c in [c for c in R.columns if c.startswith('lic') and c not in ('lic_days_to_expiry', 'lic_days_since_start')]:
    R[c] = R[c].fillna(0)
R.to_parquet('feat_extra3.parquet'); print(R.shape)
