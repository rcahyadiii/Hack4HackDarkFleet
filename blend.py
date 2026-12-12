"""Final blend: average pipeline runs (versions given on the command line, optional :weight), re-tune per-class bias on the blended OOF.
Usage: python blend.py OUT_VERSION v1[:w] v2[:w] ..."""
import sys, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score
lab = pd.read_csv('train_labels.csv').set_index('ship_id').label
classes = sorted(lab.unique()); K = len(classes); y = lab.map({c: i for i, c in enumerate(classes)}).values
FB = pd.read_parquet('feat_bb.parquet', columns=['is_test'])
test_ids = pd.read_csv('sample_submission.csv').id
OUT = sys.argv[1] if len(sys.argv) > 1 else '5'
spec = sys.argv[2:] if len(sys.argv) > 2 else ['3', '4']
vw = [(s.split(':')[0], float(s.split(':')[1]) if ':' in s else 1.0) for s in spec]
tw = sum(w for _, w in vw)
oof = sum(w * np.load(f'oof_v{v}.npy') for v, w in vw) / tw
pb = sum(w * np.load(f'pbb_v{v}.npy') for v, w in vw) / tw
mf1 = lambda p, w=1: f1_score(y, (p * w).argmax(1), average='macro')
# bias tuned on half the OOF, checked on the other half, to measure how much it overfits
rng = np.random.RandomState(0); idx = rng.permutation(len(y)); A, B = idx[:len(y)//2], idx[len(y)//2:]
def tune(p, yy, iters=2):
    w = np.ones(K); grid = np.exp(np.linspace(-1.5, 1.5, 21))
    for _ in range(iters):
        for k in range(K):
            sc = [f1_score(yy, (p * np.where(np.arange(K) == k, g, w)).argmax(1), average='macro') for g in grid]
            w[k] = grid[int(np.argmax(sc))]
    return w
wA = tune(oof[A], y[A])
honest = f1_score(y[B], (oof[B] * wA).argmax(1), average='macro'); raw_B = f1_score(y[B], oof[B].argmax(1), average='macro')
w = tune(oof, y)
res = {'oof_blend_raw': mf1(oof), 'oof_blend_bias': mf1(oof, w), 'holdout_half_raw': raw_B, 'holdout_half_bias_tuned_on_other_half': honest}
print(json.dumps(res, indent=1))
pred = np.array(classes)[(pb * w).argmax(1)]
sub = pd.DataFrame({'id': FB.index, 'label': pred}).set_index('id').loc[test_ids].reset_index()
sub.to_csv(f'submission_v{OUT}.csv', index=False)
res['per_class'] = dict(zip(classes, np.round(f1_score(y, (oof * w).argmax(1), average=None), 3).tolist()))
res['test_dist'] = sub.label.value_counts().to_dict(); json.dump(res, open(f'cv_log_v{OUT}.json', 'w'), indent=1)
print(sub.shape, sub.id.nunique(), sub.label.nunique()); print(sub.label.value_counts().to_string()); res['blend'] = spec; json.dump(res, open(f'cv_log_v{OUT}.json', 'w'), indent=1)
