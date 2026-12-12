"""Dark Fleet round 2: per-ship feature engineering.

All features are built to be sea-agnostic (no raw lat/lon), so a model trained on the
Arabian Sea transfers to the Bay of Bengal. Multi-ship (encounter) features are computed
within each sea: train pings with train pings, test pings with test + unlabelled pings.
"""
import numpy as np
import pandas as pd
from matplotlib.path import Path

D = '.'
LON0 = {'AS': 60.0, 'BB': 80.0}
R_EARTH = 6371.0


def hav(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def angdiff(a, b):
    d = (a - b + 180) % 360 - 180
    return np.abs(d)


def load(name):
    p = pd.read_parquet(f'{D}/{name}')
    n0 = p.groupby('ship_id').size().rename('n_raw')
    p = p.drop_duplicates(['ship_id', 'ts']).sort_values(['ship_id', 'ts']).reset_index(drop=True)
    return p, n0


def ping_level(p, region):
    """Add per-ping derived columns (diffs within ship)."""
    same = (p.ship_id.values[1:] == p.ship_id.values[:-1])
    same = np.r_[False, same]
    dt = np.r_[np.nan, np.diff(p.ts.values)].astype(float)
    dist = np.r_[np.nan, hav(p.lat.values[:-1], p.lon.values[:-1], p.lat.values[1:], p.lon.values[1:])]
    dt[~same] = np.nan
    dist[~same] = np.nan
    p['dt_h'] = dt / 3600
    p['step_km'] = dist
    p['impl_kn'] = np.where(p.dt_h > 0, dist / 1.852 / np.maximum(p.dt_h, 1 / 360), np.nan)
    if region == 'BB' and __import__('os').environ.get('BB_SCALE'):
        p['impl_kn'] = p.impl_kn / float(__import__('os').environ['BB_SCALE'])
    dcog = np.r_[np.nan, (np.diff(p.cog.values) + 180) % 360 - 180]
    dcog[~same] = np.nan
    p['dcog'] = np.abs(dcog)
    p['turn_rate'] = p.dcog / np.maximum(p.dt_h * 60, 1)  # deg per minute
    dsog = np.r_[np.nan, np.diff(p.sog.values)]
    dsog[~same] = np.nan
    p['dsog'] = np.abs(dsog)
    hd = p.heading.where(p.heading != 511)
    p['hd_cog'] = angdiff(hd, p.cog)
    p['cur_cog'] = angdiff(p.cog, p.current_dir)
    p['sog_minus_cur'] = p.sog - p.current_speed
    # implied speed mismatch with reported speed
    p['spd_mismatch'] = (p.impl_kn - p.sog).abs()
    p['jump'] = ((p.impl_kn > 40) & (p.step_km > 5)).astype(np.int8)
    # terrestrial reception far offshore is physically suspicious
    p['T'] = (p.receiver == 'T').astype(np.int8)
    p['T_far'] = ((p.receiver == 'T') & (p.dist_shore_km > 90)).astype(np.int8)
    p['S_near'] = ((p.receiver == 'S') & (p.dist_shore_km < 20)).astype(np.int8)
    # dim change (identity swap)
    for c in ['dim_bow', 'dim_stern', 'draught']:
        d = np.r_[0, np.diff(p[c].fillna(-1).values)]
        d[~same] = 0
        p[c + '_chg'] = (np.abs(d) > 0.5).astype(np.int8)
    for c in ['firmware', 'ais_class', 'msg_type', 'destination']:
        v = p[c].astype(str).values
        ch = np.r_[False, v[1:] != v[:-1]] & same
        p[c + '_chg'] = ch.astype(np.int8)
    # sectors
    lat_i = np.floor((p.lat - 8) / 2).astype(int)
    lon_i = np.floor((p.lon - LON0[region]) / 2).astype(int)
    ok = (lat_i >= 0) & (lat_i <= 7) & (lon_i >= 0) & (lon_i <= 6)
    p['sector'] = np.where(ok, region + lat_i.astype(str) + '-' + lon_i.astype(str), 'NA')
    p['slow'] = (p.sog < 1).astype(np.int8)
    p['fishspd'] = ((p.sog >= 1) & (p.sog <= 6)).astype(np.int8)
    p['fast'] = (p.sog > 8).astype(np.int8)
    p['nav7'] = (p.nav_status == 7).astype(np.int8)
    return p


def zone_flags(p, region):
    z = pd.read_csv(f'{D}/protected_zones.csv')
    z = z[z.region == region]
    inz = np.zeros(len(p), dtype=bool)
    pts = np.c_[p.lon.values, p.lat.values]
    for zid, g in z.groupby('zone_id'):
        g = g.sort_values('vertex')
        path = Path(np.c_[g.lon.values, g.lat.values])
        inz |= path.contains_points(pts)
    p['in_mpa'] = inz.astype(np.int8)
    p['mpa_fish'] = (p.in_mpa & (p.fishspd | p.nav7)).astype(np.int8)
    return p


def licence_flags(p):
    lic = pd.read_csv(f'{D}/licences.csv')
    lic['f'] = pd.to_datetime(lic.valid_from).astype('int64') // 10**9
    lic['t'] = pd.to_datetime(lic.valid_to).astype('int64') // 10**9 + 86400
    key = p[['ship_id', 'sector', 'ts']].reset_index()
    m = key.merge(lic[['ship_id', 'sector_id', 'f', 't', 'gear']], left_on=['ship_id', 'sector'],
                  right_on=['ship_id', 'sector_id'], how='inner')
    m['valid'] = (m.ts >= m.f) & (m.ts <= m.t)
    m['sector_ok'] = True
    agg = m.groupby('index').agg(sector_ok=('sector_ok', 'max'), valid=('valid', 'max'))
    p['lic_sector'] = 0
    p['lic_valid'] = 0
    p.loc[agg.index, 'lic_sector'] = agg.sector_ok.astype(int).values
    p.loc[agg.index, 'lic_valid'] = agg.valid.astype(int).values
    for g in ['trawl', 'longline', 'purse_seine']:
        mg = m[m.valid & (m.gear == g)]
        p['lic_' + g] = 0
        p.loc[mg['index'].unique(), 'lic_' + g] = 1
    fishing_like = (p.fishspd | p.nav7).astype(bool)
    p['fish_nolic'] = (fishing_like & (p.lic_valid == 0)).astype(np.int8)
    p['fish_lic'] = (fishing_like & (p.lic_valid == 1)).astype(np.int8)
    return p


def ship_agg(p):
    g = p.groupby('ship_id')
    q = lambda c, x: g[c].quantile(x)
    F = pd.DataFrame({
        'n': g.size(),
        'hours': (g.ts.max() - g.ts.min()) / 3600,
        'sog_mean': g.sog.mean(), 'sog_std': g.sog.std(), 'sog_max': g.sog.max(),
        'sog_med': g.sog.median(), 'sog_q10': q('sog', .1), 'sog_q90': q('sog', .9),
        'slow': g.slow.mean(), 'fishspd': g.fishspd.mean(), 'fast': g.fast.mean(),
        'dcog_mean': g.dcog.mean(), 'dcog_med': g.dcog.median(), 'dcog_q90': q('dcog', .9),
        'turn_mean': g.turn_rate.mean(), 'turn_q90': q('turn_rate', .9),
        'dsog_mean': g.dsog.mean(), 'dsog_q90': q('dsog', .9),
        'hd_cog_mean': g.hd_cog.mean(), 'hd_cog_med': g.hd_cog.median(), 'hd_na': g.hd_cog.apply(lambda s: s.isna().mean()),
        'cur_cog_mean': g.cur_cog.mean(), 'cur_spd': g.current_speed.mean(),
        'sog_minus_cur': g.sog_minus_cur.mean(),
        'rot_na': g.rot.apply(lambda s: (s == -128).mean()), 'rot_absmean': g.rot.apply(lambda s: s[s != -128].abs().mean()),
        'step_sum': g.step_km.sum(),
        'dt_med': g.dt_h.median(), 'dt_max': g.dt_h.max(), 'dt_q90': q('dt_h', .9), 'dt_std': g.dt_h.std(),
        'gap2': g.dt_h.apply(lambda s: (s > 2).sum()), 'gap6': g.dt_h.apply(lambda s: (s > 6).sum()),
        'gap_time_share': g.dt_h.apply(lambda s: s[s > 2].sum()),
        'impl_max': g.impl_kn.max(), 'impl_q90': q('impl_kn', .9),
        'spd_mis_mean': g.spd_mismatch.mean(), 'spd_mis_q90': q('spd_mismatch', .9), 'spd_mis_max': g.spd_mismatch.max(),
        'jumps': g.jump.sum(), 'step_max': g.step_km.max(),
        'T': g['T'].mean(), 'T_far': g.T_far.mean(), 'T_far_n': g.T_far.sum(), 'S_near': g.S_near.mean(),
        'rssi_mean': g.rssi.mean(), 'rssi_std': g.rssi.std(), 'rssi_max': g.rssi.max(),
        'shore_mean': g.dist_shore_km.mean(), 'shore_min': g.dist_shore_km.min(), 'shore_max': g.dist_shore_km.max(),
        'shore_std': g.dist_shore_km.std(),
        'depth_mean': g.depth_m.mean(), 'depth_min': g.depth_m.min(), 'depth_std': g.depth_m.std(),
        'wind': g.wind_speed.mean(), 'wave': g.wave_height.mean(), 'night': g.is_night.mean(),
        'draught_mean': g.draught.mean(), 'draught_std': g.draught.std(), 'draught_na': g.draught.apply(lambda s: s.isna().mean()),
        'dim_len': (g.dim_bow.median() + g.dim_stern.median()),
        'classB': g.ais_class.apply(lambda s: (s == 'B').mean()),
        'msg18': g.msg_type.apply(lambda s: (s == 18).mean()),
        'n_dest': g.destination.nunique(), 'n_fw': g.firmware.nunique(), 'n_sector': g.sector.nunique(),
        'in_mpa': g.in_mpa.mean(), 'mpa_fish': g.mpa_fish.mean(), 'mpa_fish_n': g.mpa_fish.sum(),
        'lic_sector': g.lic_sector.mean(), 'lic_valid': g.lic_valid.mean(),
        'lic_trawl': g.lic_trawl.mean(), 'lic_longline': g.lic_longline.mean(), 'lic_purse_seine': g.lic_purse_seine.mean(),
        'fish_nolic': g.fish_nolic.mean(), 'fish_lic': g.fish_lic.mean(),
    })
    for c in ['dim_bow_chg', 'dim_stern_chg', 'draught_chg', 'firmware_chg', 'ais_class_chg', 'msg_type_chg', 'destination_chg']:
        F[c] = g[c].sum()
    for s in [0, 1, 2, 5, 7, 8, 15]:
        F[f'nav{s}'] = g.nav_status.apply(lambda x, s=s: (x == s).mean())
    F['nav_nuniq'] = g.nav_status.nunique()
    # nav status vs behaviour disagreement
    F['nav0_slow'] = (p.assign(v=(p.nav_status == 0) & (p.sog < 0.5)).groupby('ship_id').v.mean())
    F['nav1_moving'] = (p.assign(v=(p.nav_status == 1) & (p.sog > 3)).groupby('ship_id').v.mean())
    F['nav7_fast'] = (p.assign(v=(p.nav_status == 7) & (p.sog > 9)).groupby('ship_id').v.mean())
    # displacement / straightness
    first = g[['lat', 'lon']].first(); last = g[['lat', 'lon']].last()
    F['disp_km'] = hav(first.lat, first.lon, last.lat, last.lon)
    F['straight'] = F.disp_km / (F.step_sum + 1e-3)
    F['bbox_km'] = hav(g.lat.min(), g.lon.min(), g.lat.max(), g.lon.max())
    F['rg_km'] = np.sqrt(g.lat.var() + g.lon.var()) * 111
    F['msg_rate'] = F.n / (F.hours + 0.1)
    # slow-period stats (drift vs anchor)
    sl = p[p.sog < 2].groupby('ship_id')
    F['slow_cur_cog'] = sl.cur_cog.mean()
    F['slow_dcog'] = sl.dcog.mean()
    F['slow_sog_cur'] = sl.sog_minus_cur.mean()
    F['slow_shore'] = sl.dist_shore_km.mean()
    # gap context: where/how ship went dark
    gp = p[p.dt_h > 2]
    gg = gp.groupby('ship_id')
    F['gap_shore'] = gg.dist_shore_km.mean()
    F['gap_T'] = gg['T'].mean()
    F['gap_jump_km'] = gg.step_km.max()
    F['gap_impl'] = gg.impl_kn.max()
    # segment halves: sog change between halves (breakdown, rescue)
    p['_half'] = (p.ts - p.groupby('ship_id').ts.transform('min')) / ((p.groupby('ship_id').ts.transform('max') - p.groupby('ship_id').ts.transform('min')) + 1) < 0.5
    h = p.groupby(['ship_id', '_half']).sog.mean().unstack()
    F['sog_half_diff'] = (h.get(True) - h.get(False))
    F['n_raw_dup'] = 0
    return F


def side_tables(ids):
    v = pd.read_csv(f'{D}/vessels.csv').set_index('ship_id')
    F = pd.DataFrame(index=ids)
    F['vtype'] = v.vessel_type.reindex(ids)
    F['length'] = v.length_m.reindex(ids)
    F['gt'] = v.gross_tonnage.reindex(ids)
    F['age'] = 2026 - v.year_built.reindex(ids)
    F['has_imo'] = v.has_imo.reindex(ids)
    F['flag'] = v.flag.reindex(ids)
    own = v.owner_id.value_counts()
    F['owner_size'] = v.owner_id.reindex(ids).map(own).values
    rh = pd.read_csv(f'{D}/registry_history.csv')
    rh['date'] = pd.to_datetime(rh.date)
    for fld in ['flag', 'name']:
        r = rh[rh.field == fld]
        F[f'n_{fld}_chg'] = r.groupby('ship_id').size().reindex(ids).fillna(0).values
        F[f'n_{fld}_chg_2y'] = r[r.date > '2024-09-01'].groupby('ship_id').size().reindex(ids).fillna(0).values
        F[f'last_{fld}_chg_days'] = (pd.Timestamp('2026-09-01') - r.groupby('ship_id').date.max()).dt.days.reindex(ids).values
    # owner-level registry churn (sanctions networks)
    own_id = v.owner_id
    chg = rh.groupby('ship_id').size().reindex(v.index).fillna(0)
    own_churn = chg.groupby(own_id).mean()
    F['owner_churn'] = own_id.reindex(ids).map(own_churn).values
    pc = pd.read_csv(f'{D}/port_calls.csv')
    pc['arr'] = pd.to_datetime(pc.arrival, format='ISO8601'); pc['dep'] = pd.to_datetime(pc.departure, format='ISO8601')
    pc['stay_h'] = (pc.dep - pc.arr).dt.total_seconds() / 3600
    ports = pd.read_csv(f'{D}/ports.csv').set_index('port_id')
    pc['kind'] = pc.port_id.map(ports.kind)
    gpc = pc.groupby('ship_id')
    F['pc_n'] = gpc.size().reindex(ids).fillna(0).values
    F['pc_ports'] = gpc.port_id.nunique().reindex(ids).fillna(0).values
    F['pc_stay'] = gpc.stay_h.mean().reindex(ids).values
    F['pc_anch'] = pc[pc.kind == 'offshore_anchorage'].groupby('ship_id').size().reindex(ids).fillna(0).values
    F['pc_fishport'] = pc[pc.kind == 'fishing'].groupby('ship_id').size().reindex(ids).fillna(0).values
    return F


def port_feats(p, region):
    ports = pd.read_csv(f'{D}/ports.csv')
    ports = ports[ports.region == region]
    F = {}
    lat, lon = p.lat.values, p.lon.values
    dc = np.full(len(p), 1e9); da = np.full(len(p), 1e9)
    for _, r in ports.iterrows():
        d = hav(lat, lon, r.lat, r.lon)
        if r.kind == 'offshore_anchorage':
            da = np.minimum(da, d)
        else:
            dc = np.minimum(dc, d)
    p['d_port'] = dc; p['d_anch'] = da
    g = p.groupby('ship_id')
    F = pd.DataFrame({'d_port_mean': g.d_port.mean(), 'd_port_min': g.d_port.min(),
                      'd_anch_mean': g.d_anch.mean(), 'd_anch_min': g.d_anch.min()})
    # declared destination: valid port of this sea? distance to declared destination change
    pr = ports.set_index('port_id')
    dest_ok = p.destination.isin(pr.index)
    F['dest_valid'] = dest_ok.groupby(p.ship_id).mean()
    dl = p.destination.map(pr.lat); dn = p.destination.map(pr.lon)
    p['d_dest'] = hav(lat, lon, dl.values, dn.values)
    g = p.groupby('ship_id')
    F['d_dest_first'] = g.d_dest.first(); F['d_dest_last'] = g.d_dest.last()
    F['dest_approach'] = (F.d_dest_first - F.d_dest_last) / (F.d_dest_first + 1)
    return F


def encounters(p, labels_vtype, bin_s=900, cell=0.02, rad_km=1.5):
    """Ships close together at the same time. p must contain all ships of a sea."""
    b = p[['ship_id', 'ts', 'lat', 'lon', 'sog', 'nav_status']].copy()
    b['tb'] = b.ts // bin_s
    b = b.groupby(['ship_id', 'tb']).agg(lat=('lat', 'mean'), lon=('lon', 'mean'), sog=('sog', 'mean'),
                                         nav2=('nav_status', lambda s: (s == 2).mean())).reset_index()
    b['cx'] = np.floor(b.lon / cell).astype(int); b['cy'] = np.floor(b.lat / cell).astype(int)
    b['sid'] = b.ship_id.astype('category').cat.codes
    cats = b.ship_id.astype('category').cat.categories
    pairs = []
    base = b[['sid', 'tb', 'cx', 'cy', 'lat', 'lon', 'sog', 'nav2']]
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            o = base.copy(); o['cx'] += dx; o['cy'] += dy
            m = base.merge(o, on=['tb', 'cx', 'cy'], suffixes=('', '_o'))
            m = m[m.sid < m.sid_o]
            if len(m):
                m['d'] = hav(m.lat.values, m.lon.values, m.lat_o.values, m.lon_o.values)
                pairs.append(m[m.d < rad_km][['sid', 'sid_o', 'tb', 'd', 'sog', 'sog_o', 'nav2', 'nav2_o']])
    pr = pd.concat(pairs)
    # symmetric
    a = pr.rename(columns={'sid': 'me', 'sid_o': 'ot', 'sog': 'sog_me', 'sog_o': 'sog_ot', 'nav2': 'nav2_me', 'nav2_o': 'nav2_ot'})
    bb = pr.rename(columns={'sid_o': 'me', 'sid': 'ot', 'sog_o': 'sog_me', 'sog': 'sog_ot', 'nav2_o': 'nav2_me', 'nav2': 'nav2_ot'})
    e = pd.concat([a, bb], ignore_index=True)
    e['me'] = cats[e.me.values]; e['ot'] = cats[e.ot.values]
    e['ot_type'] = e.ot.map(labels_vtype).fillna('unk')
    e['both_slow'] = ((e.sog_me < 2) & (e.sog_ot < 2)).astype(int)
    # per pair duration
    pairdur = e.groupby(['me', 'ot']).agg(nb=('tb', 'nunique'), slow=('both_slow', 'sum'), dmin=('d', 'min'),
                                         ot_type=('ot_type', 'first'), nav2_ot=('nav2_ot', 'max'), nav2_me=('nav2_me', 'max'),
                                         sog_ot=('sog_ot', 'mean'), sog_me=('sog_me', 'mean')).reset_index()
    pairdur = pairdur.sort_values('slow', ascending=False)
    G = pairdur.groupby('me')
    F = pd.DataFrame({'enc_n': G.size(), 'enc_maxbins': G.nb.max(), 'enc_maxslow': G.slow.max(),
                      'enc_sumslow': G.slow.sum(), 'enc_dmin': G.dmin.min()})
    top = G.head(1).set_index('me')
    F['enc_top_type'] = top.ot_type
    F['enc_top_nav2_ot'] = top.nav2_ot; F['enc_top_nav2_me'] = top.nav2_me
    F['enc_top_sog_ot'] = top.sog_ot; F['enc_top_sog_me'] = top.sog_me
    F['enc_top_slow'] = top.slow
    long = pairdur[pairdur.slow >= 2]
    for t in ['tanker', 'bunker', 'reefer', 'fishing', 'cargo', 'tug', 'research']:
        F[f'enc_{t}'] = long[long.ot_type == t].groupby('me').size()
    F = F.fillna({c: 0 for c in F.columns if c.startswith('enc_') and c not in ('enc_top_type',)})
    return F


def swap_feats(p, bin_s=1800):
    """Identity swap: at the swap time ship A's ID jumps onto B's track and vice versa.
    Find each ship's biggest position jump and look for another ship jumping at the same
    time, where A's post-jump position ~ B's pre-jump position."""
    j = p[(p.step_km > 3)].copy()
    j = j.sort_values('step_km', ascending=False).drop_duplicates('ship_id')
    idx = j.index
    prev = p.loc[idx - 1, ['lat', 'lon']].values
    j['plat'] = prev[:, 0]; j['plon'] = prev[:, 1]
    j['tb'] = j.ts // bin_s
    a = j[['ship_id', 'tb', 'lat', 'lon', 'plat', 'plon', 'step_km']]
    out = []
    for dt in (-1, 0, 1):
        o = a.copy(); o['tb'] += dt
        m = a.merge(o, on='tb', suffixes=('', '_o'))
        m = m[m.ship_id != m.ship_id_o]
        m['d_cross'] = hav(m.lat.values, m.lon.values, m.plat_o.values, m.plon_o.values)
        out.append(m[['ship_id', 'd_cross']])
    if not out:
        return pd.DataFrame()
    m = pd.concat(out)
    F = m.groupby('ship_id').d_cross.min().rename('swap_dcross').to_frame()
    F['swap_match'] = (F.swap_dcross < 5).astype(int)
    return F


def build(pings_list, region, vtype):
    """pings_list: list of (name, df). Returns per-ship feature frame for all ships in the sea."""
    p = pd.concat([d for _, d in pings_list], ignore_index=True).sort_values(['ship_id', 'ts']).reset_index(drop=True)
    p = ping_level(p, region)
    p = zone_flags(p, region)
    p = licence_flags(p)
    F = ship_agg(p)
    F = F.join(port_feats(p, region))
    F = F.join(encounters(p, vtype))
    F = F.join(swap_feats(p))
    F['swap_match'] = F.swap_match.fillna(0)
    for c in [c for c in F.columns if c.startswith('enc_') and c != 'enc_top_type']:
        if c in ('enc_n', 'enc_maxbins', 'enc_maxslow', 'enc_sumslow') or c[4:] in ('tanker', 'bunker', 'reefer', 'fishing', 'cargo', 'tug', 'research'):
            F[c] = F[c].fillna(0)
    F = F.join(side_tables(F.index))
    return F
