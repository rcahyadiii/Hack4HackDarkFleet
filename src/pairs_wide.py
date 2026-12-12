"""Wider encounter pairs: same 1-hour bin, within 5 km (catches transfers the 15-min / 1.5-km pairs miss)."""
import pandas as pd
exec(open('src/pairs.py').read().split("cols=")[0])
cols = ['ship_id', 'ts', 'lat', 'lon', 'sog']
tr = pd.read_parquet('train_pings.parquet', columns=cols).drop_duplicates(['ship_id', 'ts'])
pairs(tr, 3600, 0.05, 5).to_parquet('pairs_as_w.parquet')
bb = pd.concat([pd.read_parquet(f, columns=cols) for f in ['test_pings.parquet', 'unlabelled_pings.parquet']]).drop_duplicates(['ship_id', 'ts'])
pairs(bb, 3600, 0.05, 5).to_parquet('pairs_bb_w.parquet'); print('done')
