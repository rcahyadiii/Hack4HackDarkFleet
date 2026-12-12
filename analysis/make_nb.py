import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md("""# Dark Fleet · Round 2 — AIS behaviour classification

**Task:** classify each Bay of Bengal test ship into one of 18 behaviours. **Metric:** macro-F1 over 18 classes.
**Main difficulty:** training data is a *different sea* (Arabian Sea), ~10% of training labels are wrong, and some
behaviours only appear when ships are looked at together or joined to the side tables.

**Approach**
1. Per-ship features from pings: kinematics, speed-band profile, turning / circling, survey-line geometry (axial course concentration, U-turns, straight legs), gaps (going dark), implied vs reported speed and terrestrial reception far offshore (GPS spoofing), static-data changes (identity swap), protected-zone fishing and distance to zones, licence validity per sector/date/gear plus ship-level licence detail (gears licensed now, expiry), ports and anchorages, declared destination.
2. Side tables: registry (type, size, age, IMO), flag / name change history and owner churn (sanctions), port calls.
3. Multi-ship features: ships within 1.5 km in the same 15-minute bin (encounters, both slow = transfer), computed within each sea (train with train; test with test + unlabelled).
4. **Domain shift:** adversarial validation shows the Bay of Bengal fleet is ~20% shorter, ~17% slower, reports less often and has noisier GPS. Every feature with single-feature adversarial AUC > 0.56 is replaced by its percentile rank *within sea and vessel type*.
5. LightGBM (extra-trees, strong L2) with 5-fold stratified CV; noisy-label down-weighting from OOF; stage 2 adds the predicted class probabilities of each ship's encounter partner and a **gear-vs-licence mismatch** (predicted gear from stage 1 vs gears the ship is licensed for); pseudo-labels from confident Bay of Bengal predictions; per-class bias tuned on OOF for macro-F1.
""")
code("""import os, json, subprocess, sys, numpy as np, pandas as pd
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40)
if os.path.basename(os.getcwd()) == 'notebooks': os.chdir('..')  # run everything from the repo root
assert os.path.exists('train_labels.csv'), 'put the competition data files in the repo root'""")
md("## EDA")
code("""lab = pd.read_csv('train_labels.csv'); v = pd.read_csv('vessels.csv')
print(lab.label.value_counts())
pd.crosstab(lab.merge(v, on='ship_id').label, lab.merge(v, on='ship_id').vessel_type)""")
md("Vessel type is a weak guide: e.g. many `cargo_transit` ships are registered as tankers and many `trawling` ships as research vessels, so behaviour has to come from the tracks.")
md("## Feature building (cached to parquet; delete the files to rebuild, ~8 min)")
code("""steps = [('feat_as.parquet', 'src/build_features.py'), ('feat_extra.parquet', 'src/extra_feats.py'),
         ('feat_extra2.parquet', 'src/extra_feats2.py'), ('feat_extra3.parquet', 'src/extra_feats3.py'), ('pairs_as.parquet', 'src/pairs.py')]
for out, script in steps:
    if not os.path.exists(out):
        subprocess.run([sys.executable, script], check=True)
FA = pd.read_parquet('feat_as.parquet'); FB = pd.read_parquet('feat_bb.parquet')
print(FA.shape, FB.shape)""")
md("## Adversarial validation: what changes between the two seas")
code("""from sklearn.metrics import roc_auc_score
yy = np.r_[np.zeros(len(FA)), np.ones(len(FB))]
rows = []
for c in [c for c in FA.columns if FA[c].dtype.kind in 'fiub' and c not in ('is_test', 'n_raw_dup')]:
    a = roc_auc_score(yy, pd.concat([FA[c], FB[c]]).fillna(-999)); rows.append((c, max(a, 1 - a),
        FA[c].median(), FB[c].median()))
pd.DataFrame(rows, columns=['feature', 'adv_auc', 'median_AS', 'median_BB']).sort_values('adv_auc', ascending=False).head(15)""")
code("""pd.DataFrame({'AS': FA.groupby('vtype').length.median(), 'BB': FB.groupby('vtype').length.median(),
              'AS_sog': FA.groupby('vtype').sog_med.median(), 'BB_sog': FB.groupby('vtype').sog_med.median()})""")
md("## Training pipeline (`pipeline.py`): CV → noise handling → partner stacking → pseudo-labels → bias tuning")
code("""# six seeds of the same pipeline (cached: delete oof_vN.npy to retrain, ~6 min each)
RUNS = {'6': 0, '7': 10, '8': 20, '11': 30, '12': 40, '13': 50}
for ver, so in RUNS.items():
    if not os.path.exists(f'oof_v{ver}.npy'):
        subprocess.run([sys.executable, 'src/pipeline.py', ver], env={**os.environ, 'SEED_OFFSET': str(so)}, check=True)
pd.DataFrame({v: {k: round(x, 4) for k, x in json.load(open(f'cv_log_v{v}.json')).items() if k.startswith('oof')} for v in RUNS})""")
code("""log = json.load(open('cv_log_v6.json'))
pd.Series(log['per_class_oof']).sort_values().to_frame('OOF F1 (seed 0)')""")
code("""pd.Series(log['top_features']).head(20).to_frame('gain')""")
md("## Final: average of the six seeds, per-class bias re-tuned on the blended OOF, honest check on a held-out half")
code("""r = subprocess.run([sys.executable, 'src/blend.py', '14', '6', '7', '8', '11', '12', '13'], capture_output=True, text=True); print(r.stdout)
sub = pd.read_csv('submission_v14.csv'); print(sub.shape, sub.id.nunique())""")
md("## Variant: stronger Bay of Bengal pseudo-labelling (threshold 0.65, weight 0.8), 3 seeds -> submission_v18")
code("""RUNS2 = {'15': 0, '16': 10, '17': 20}
for ver, so in RUNS2.items():
    if not os.path.exists(f'oof_v{ver}.npy'):
        subprocess.run([sys.executable, 'src/pipeline.py', ver], env={**os.environ, 'SEED_OFFSET': str(so), 'PSEUDO_T': '0.65', 'PSEUDO_W': '0.8'}, check=True)
r = subprocess.run([sys.executable, 'src/blend.py', '18', '15', '16', '17'], capture_output=True, text=True); print(r.stdout)""")
md("""## Notes
- OOF scores are measured against **noisy** labels (~10% wrong), so they understate true accuracy.
- The OOF is in-sea (Arabian Sea); the shift handling is what protects the Bay of Bengal score. Before rank-normalisation the test predictions collapsed onto a few classes (e.g. 6 `cargo_transit` out of 15,000); after it the predicted mix is plausible.
- The per-class bias is tuned on OOF (+0.02 on a held-out half).\n- Leaderboard: v5 scored 0.3849 public. v6 added survey-line, zone-distance, licence-detail and gear-mismatch features (honest CV 0.360 → 0.379); v9 (3 seeds) scored 0.3919 public. v14 averages 6 seeds (scored 0.3858 public, i.e. seed noise). v18 uses stronger pseudo-labelling for the new sea.\n- Tried and dropped: wider meetings (1 h / 5 km) with partner predictions and gap-ratio features (`V10=1` in `pipeline.py`): no CV gain on the same seed.""")
nb['cells'] = C
nbf.write(nb, 'notebooks/dark_fleet_round2.ipynb')
