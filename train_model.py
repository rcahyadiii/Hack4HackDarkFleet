import sys, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

SUF = sys.argv[1] if len(sys.argv) > 1 else ''
FA = pd.read_parquet(f'feat_as{SUF}.parquet')
FB = pd.read_parquet(f'feat_bb{SUF}.parquet')
lab = pd.read_csv('train_labels.csv').set_index('ship_id').label
FA = FA.loc[FA.index.intersection(lab.index)]
y_str = lab.reindex(FA.index)
classes = sorted(lab.unique())
cid = {c: i for i, c in enumerate(classes)}
y = y_str.map(cid).values

CATS = ['vtype', 'enc_top_type', 'flag']
DROP = ['is_test', 'n_raw_dup']
feats = [c for c in FA.columns if c not in DROP]
for c in CATS:
    allv = pd.concat([FA[c], FB[c]]).astype(str)
    cat = pd.CategoricalDtype(sorted(allv.unique()))
    FA[c] = FA[c].astype(str).astype(cat); FB[c] = FB[c].astype(str).astype(cat)
X, XB = FA[feats], FB[feats]

P = dict(objective='multiclass', num_class=len(classes), learning_rate=0.05, num_leaves=31,
         min_child_samples=30, feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1,
         lambda_l2=2.0, verbose=-1, num_threads=10)


def cw(yy):
    cnt = np.bincount(yy, minlength=len(classes))
    w = (len(yy) / (len(classes) * np.maximum(cnt, 1))) ** 0.5
    return w[yy]


def cv(X, y, weight=None, rounds=600, seed=0):
    oof = np.zeros((len(y), len(classes)))
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    its = []
    for tr, va in skf.split(X, y):
        w = cw(y[tr]) * (weight[tr] if weight is not None else 1)
        d = lgb.Dataset(X.iloc[tr], y[tr], weight=w)
        dv = lgb.Dataset(X.iloc[va], y[va])
        m = lgb.train({**P, 'seed': seed}, d, rounds, valid_sets=[dv], callbacks=[lgb.early_stopping(50, verbose=False)])
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration); its.append(m.best_iteration)
    return oof, int(np.mean(its))


def tune_bias(prob, y, iters=3):
    w = np.ones(prob.shape[1])
    grid = np.exp(np.linspace(-1.5, 1.5, 25))
    for _ in range(iters):
        for k in range(prob.shape[1]):
            best, bv = -1, w[k]
            for g in grid:
                w2 = w.copy(); w2[k] = g
                s = f1_score(y, (prob * w2).argmax(1), average='macro')
                if s > best: best, bv = s, g
            w[k] = bv
    return w


if __name__ == '__main__':
    t = time.time()
    oof, nit = cv(X, y)
    print('OOF macroF1 raw', f1_score(y, oof.argmax(1), average='macro'), 'iters', nit, time.time() - t, flush=True)
    print(pd.Series(f1_score(y, oof.argmax(1), average=None), index=classes).round(3).to_string())


def em_prior(prob, prior_tr, iters=50):
    """Saerens EM: estimate test class priors under label shift."""
    pt = prior_tr.copy()
    for _ in range(iters):
        q = prob * (pt / prior_tr); q /= q.sum(1, keepdims=True)
        pt = q.mean(0)
    return pt, q
