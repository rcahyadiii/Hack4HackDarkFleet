"""Full pipeline: features -> CV -> noise cleaning -> partner stacking -> bias tuning -> prior shift -> pseudo-labels."""
import sys, time, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

t0 = time.time()
FA = pd.read_parquet('feat_as.parquet')
FB = pd.read_parquet(__import__('os').environ.get('FB_FILE', 'feat_bb.parquet'))
EX = pd.read_parquet('feat_extra.parquet').join(pd.read_parquet('feat_extra2.parquet')).join(pd.read_parquet('feat_extra3.parquet'))
FA = FA.join(EX); FB = FB.join(EX)
lab = pd.read_csv('train_labels.csv').set_index('ship_id').label
FA = FA.loc[lab.index]
classes = sorted(lab.unique()); K = len(classes)
cid = {c: i for i, c in enumerate(classes)}
y = lab.map(cid).values
test_ids = pd.read_csv('sample_submission.csv').id
is_test = FB.index.isin(test_ids)

# pair tables (ships within 1.5 km in the same 15-min bin)
PA = pd.read_parquet('pairs_as.parquet'); PB = pd.read_parquet('pairs_bb.parquet')
for F, Pp in ((FA, PA), (FB, PB)):
    s = Pp[Pp.slow >= 2]
    F['pair_slow_n'] = s.groupby('a').size().reindex(F.index).fillna(0)
    F['pair_nb_max'] = Pp.groupby('a').nb.max().reindex(F.index).fillna(0)

# ---- domain shift handling: the Bay of Bengal fleet is shorter, slower, reports less often and
# has noisier GPS. Features whose marginal distribution differs between seas (single-feature
# adversarial AUC > 0.56) are replaced by their percentile rank within (sea, vessel type).
from sklearn.metrics import roc_auc_score
SKIP = {'vtype', 'enc_top_type', 'flag', 'is_test', 'n_raw_dup'}
num = [c for c in FA.columns if c not in SKIP and FA[c].dtype.kind in 'fiub']
yy = np.r_[np.zeros(len(FA)), np.ones(len(FB))]
shifted = []
for c in num:
    v = pd.concat([FA[c], FB[c]]).fillna(-999).values
    a = roc_auc_score(yy, v)
    if max(a, 1 - a) > 0.56:
        shifted.append(c)
print('rank-normalised features:', len(shifted), flush=True)
for F in (FA, FB):
    grp = F.vtype.astype(str)
    # sea-level ranks of key raw features (keeps cross-type information)
    for c in ['sog_med', 'sog_max', 'length', 'dt_max', 'dt_q90', 'gap2', 'spd_mis_max', 'T_shore_max', 'impl_max']:
        F[c + '_r_sea'] = F[c].rank(pct=True)
    R = F[shifted].groupby(grp).rank(pct=True)
    F[shifted] = R
log0 = {'n_shifted': len(shifted)}

import os
V10 = os.environ.get('V10', '0') == '1'  # v10 features: wider meetings + gap ratios
if V10:
    vt_all = pd.read_csv('vessels.csv').set_index('ship_id').vessel_type
    PAw = pd.read_parquet('pairs_as_w.parquet'); PBw = pd.read_parquet('pairs_bb_w.parquet')
    for F, Pp in ((FA, PAw), (FB, PBw)):
        q = Pp[Pp.nb >= 2].copy(); q['bt'] = q.b.map(vt_all)
        F['pairw_n'] = q.groupby('a').size().reindex(F.index).fillna(0)
        F['pairw_slow_n'] = Pp[Pp.slow >= 2].groupby('a').size().reindex(F.index).fillna(0)
        F['pairw_nb_max'] = Pp.groupby('a').nb.max().reindex(F.index).fillna(0)
        for t in ['tanker', 'bunker', 'reefer', 'fishing', 'tug', 'cargo']:
            F[f'pairw_{t}'] = q[q.bt == t].groupby('a').size().reindex(F.index).fillna(0)
for F in (FA, FB):
    if V10:
        F['gap_ratio'] = F.dt_max / F.dt_med
        F['gap_q90_ratio'] = F.dt_q90 / F.dt_med
        F['gap_share_ratio'] = F.gap_time_share / (F.hours + 0.1)

CATS = ['vtype', 'enc_top_type']
DROP = ['is_test', 'n_raw_dup', 'flag']  # flag mix differs between fleets: dropped
for c in CATS:
    cat = pd.CategoricalDtype(sorted(pd.concat([FA[c], FB[c]]).astype(str).unique()))
    FA[c] = FA[c].astype(str).astype(cat); FB[c] = FB[c].astype(str).astype(cat)
feats = [c for c in FA.columns if c not in DROP]

# extra-trees + strong L2: more robust to the ~10% noisy labels (base OOF 0.334 -> 0.343)
P = dict(objective='multiclass', num_class=K, learning_rate=0.04, num_leaves=31, extra_trees=True,
         min_child_samples=40, feature_fraction=0.4, bagging_fraction=0.8, bagging_freq=1,
         lambda_l2=10.0, verbose=-1, num_threads=int(__import__('os').environ.get('NT', '10')))


def cw(yy):
    cnt = np.bincount(yy, minlength=K)
    return ((len(yy) / (K * np.maximum(cnt, 1))) ** 0.5)[yy]


def run_cv(X, y, w=None, XT=None, seed=0, rounds=2000, extra=None):
    """5-fold CV; returns OOF probs, test probs (avg of fold models). extra=(Xe, ye, we) appended to every train fold."""
    oof = np.zeros((len(y), K)); pt = np.zeros((len(XT), K)) if XT is not None else None
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for tr, va in skf.split(X, y):
        ww = cw(y[tr]) * (w[tr] if w is not None else 1)
        Xtr, ytr = X.iloc[tr], y[tr]
        if extra is not None:
            Xtr = pd.concat([Xtr, extra[0]]); ytr = np.r_[ytr, extra[1]]; ww = np.r_[ww, extra[2]]
        m = lgb.train({**P, 'seed': seed}, lgb.Dataset(Xtr, ytr, weight=ww), rounds,
                      valid_sets=[lgb.Dataset(X.iloc[va], y[va])],
                      callbacks=[lgb.early_stopping(60, verbose=False)])
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
        if XT is not None:
            pt += m.predict(XT, num_iteration=m.best_iteration) / 5
    return oof, pt, m


def mf1(y, p, w=None):
    return f1_score(y, (p * (w if w is not None else 1)).argmax(1), average='macro')


def tune_bias(prob, y, iters=2):
    w = np.ones(K); grid = np.exp(np.linspace(-1.5, 1.5, 21))
    for _ in range(iters):
        for k in range(K):
            sc = [mf1(y, prob, np.where(np.arange(K) == k, g, w)) for g in grid]
            w[k] = grid[int(np.argmax(sc))]
    return w


def em_prior(prob, prior_tr, iters=100):
    pt = prior_tr.copy()
    for _ in range(iters):
        q = prob * (pt / prior_tr); q /= q.sum(1, keepdims=True); pt = q.mean(0)
    return pt


def partner_feats(F, Pp, prob_by_id):
    """Probabilities of each ship's main partner (most slow co-located bins)."""
    s = Pp[Pp.slow >= 2].sort_values('slow', ascending=False).drop_duplicates('a')
    pp = prob_by_id.reindex(s.b.values).values
    out = pd.DataFrame(pp, index=s.a.values, columns=[f'pp_{c}' for c in classes]).reindex(F.index)
    return out


SO = int(os.environ.get('SEED_OFFSET', '0'))  # extra seeds for averaging
log = dict(log0)
X, XB = FA[feats], FB[feats]
oof0, pB0, m0 = run_cv(X, y, XT=XB, seed=SO)
log['oof_base'] = mf1(y, oof0); print('base OOF macro-F1', round(log['oof_base'], 4), time.time() - t0, flush=True)

# --- label-noise handling: down-weight samples whose OOF prob for their own label is tiny
pl = oof0[np.arange(len(y)), y]
w_noise = np.where(pl < 0.05, 0.1, np.where(pl < 0.15, 0.5, 1.0))
print('down-weighted', (w_noise < 1).sum())
if os.environ.get('DOMW', '0') == '1':
    # importance weights: emphasise training ships that look like Bay of Bengal ships
    from sklearn.model_selection import cross_val_predict
    Xd = pd.concat([X, XB]); yd = np.r_[np.zeros(len(X)), np.ones(len(XB))]
    md_ = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, verbose=-1, n_jobs=P['num_threads'])
    pall = cross_val_predict(md_, Xd, yd, cv=3, method='predict_proba')[:, 1]; pd_ = pall[:len(X)]
    from sklearn.metrics import roc_auc_score as _auc
    print('domain AUC after normalisation', round(_auc(yd, pall), 3), flush=True)
    dw = np.clip(pd_ / (1 - pd_ + 1e-6) * len(X) / len(XB), 0.25, 4.0) ** float(os.environ.get('DOMW_POW', '0.5'))
    w_noise = w_noise * dw / dw.mean()
    print('domain weights q10/q50/q90', np.round(np.quantile(dw, [.1, .5, .9]), 2), flush=True)

# --- stage 2: add partner predicted probabilities
prA = pd.DataFrame(oof0, index=FA.index); prB = pd.DataFrame(pB0, index=FB.index)
X2 = X.join(partner_feats(FA, PA, prA)); XB2 = XB.join(partner_feats(FB, PB, prB))


def gear_mismatch(F, pr):
    """Predicted gear (from stage-1 probabilities) vs the gears the ship is licensed for right now."""
    g = pr[[cid['trawling'], cid['longlining'], cid['purse_seining']]].values
    g = g / (g.sum(1, keepdims=True) + 1e-9)
    lic = np.c_[F.licnow_trawl.values > 0, F.licnow_longline.values > 0, F.licnow_purse_seine.values > 0]
    fishy = pr[[cid[c] for c in ['trawling', 'longlining', 'purse_seining', 'unlicensed_fishing', 'mpa_fishing',
                                   'going_dark', 'catch_transshipment', 'research_survey']]].values.sum(1)
    return pd.DataFrame({'gear_mismatch': (g * (~lic)).sum(1), 'gear_mismatch_x_fishy': (g * (~lic)).sum(1) * fishy,
                         'p_fishy': fishy}, index=F.index)


X2 = X2.join(gear_mismatch(FA, prA)); XB2 = XB2.join(gear_mismatch(FB, prB))
if V10:
    def partner_w(F, Pp, prob_by_id):
        s_ = Pp[Pp.nb >= 2].sort_values(['slow', 'nb'], ascending=False).drop_duplicates('a')
        return pd.DataFrame(prob_by_id.reindex(s_.b.values).values, index=s_.a.values,
                            columns=[f'pw_{c}' for c in classes]).reindex(F.index)
    X2 = X2.join(partner_w(FA, PAw, prA)); XB2 = XB2.join(partner_w(FB, PBw, prB))
oof1, pB1, m1 = run_cv(X2, y, w=w_noise, XT=XB2, seed=1 + SO)
log['oof_stage2'] = mf1(y, oof1); print('stage2 OOF macro-F1', round(log['oof_stage2'], 4), time.time() - t0, flush=True)

# --- pseudo-labels from the Bay of Bengal (unlabelled + test), confident predictions only
prior_tr = np.bincount(y, minlength=K) / len(y)
prior_bb = em_prior(pB1, prior_tr)
qB = pB1.copy()
PT = float(os.environ.get('PSEUDO_T', '0.85')); PW = float(os.environ.get('PSEUDO_W', '0.5'))
conf = qB.max(1); sel = conf > PT
print('pseudo-labelled BB ships', sel.sum(), 'of', len(sel), flush=True)
extra = (XB2[sel], qB[sel].argmax(1), PW * conf[sel])
oof2, pB2, m2 = run_cv(X2, y, w=w_noise, XT=XB2, seed=2 + SO, extra=extra)
log['oof_pseudo'] = mf1(y, oof2); print('pseudo OOF macro-F1', round(log['oof_pseudo'], 4), time.time() - t0, flush=True)

# --- blend, tune per-class bias on OOF, apply estimated BB prior shift
# optional extra self-training rounds: re-select pseudo-labels from the adapted model
for rnd in range(int(os.environ.get('PSEUDO_ROUNDS', '1')) - 1):
    PT2 = float(os.environ.get('PSEUDO_T2', str(PT)))
    conf = pB2.max(1); sel = conf > PT2
    print(f'round {rnd + 2}: pseudo-labelled', sel.sum(), flush=True)
    extra = (XB2[sel], pB2[sel].argmax(1), PW * conf[sel])
    oof2, pB2, m2 = run_cv(X2, y, w=w_noise, XT=XB2, seed=3 + rnd + SO, extra=extra)
    print(f'round {rnd + 2} OOF', round(mf1(y, oof2), 4), time.time() - t0, flush=True)
PB = float(os.environ.get('PBLEND', '0.5'))  # weight of the pseudo-labelled model
oofE = (1 - PB) * oof1 + PB * oof2; pBE = (1 - PB) * pB1 + PB * pB2
wb = tune_bias(oofE, y)
log['oof_blend'] = mf1(y, oofE); log['oof_blend_bias'] = mf1(y, oofE, wb)
print('blend OOF', round(log['oof_blend'], 4), 'with bias', round(log['oof_blend_bias'], 4), flush=True)
prior_bb = em_prior(pBE, prior_tr)
adj = 1.0  # EM prior estimate collapsed under covariate shift: not applied
final = pBE * wb * adj
pred = np.array(classes)[final.argmax(1)]
sub = pd.DataFrame({'id': FB.index, 'label': pred}).set_index('id').loc[test_ids].reset_index()
VER = sys.argv[1] if len(sys.argv) > 1 else '1'
sub.to_csv(f'submission_v{VER}.csv', index=False)
log['per_class_oof'] = dict(zip(classes, np.round(f1_score(y, (oofE * wb).argmax(1), average=None), 3).tolist()))
log['test_label_dist'] = sub.label.value_counts().to_dict()
log['bb_prior_est'] = dict(zip(classes, np.round(prior_bb, 4).tolist()))
imp = pd.Series(m1.feature_importance('gain'), index=X2.columns).sort_values(ascending=False)
log['top_features'] = imp.head(30).round(0).to_dict()
json.dump(log, open(f'cv_log_v{VER}.json', 'w'), indent=1)
np.save(f'oof_v{VER}.npy', oofE); np.save(f'pbb_v{VER}.npy', pBE)
print(json.dumps({k: v for k, v in log.items() if k != 'top_features'}, indent=1))
print('done', time.time() - t0)
