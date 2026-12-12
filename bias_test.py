import numpy as np, pandas as pd
from sklearn.metrics import f1_score
lab = pd.read_csv('train_labels.csv').set_index('ship_id').label
classes = sorted(lab.unique()); K = len(classes); y = lab.map({c: i for i, c in enumerate(classes)}).values
oof = (np.load('oof_v6.npy') + np.load('oof_v7.npy')) / 2
def tune(p, yy, iters=2):
    w = np.ones(K); grid = np.exp(np.linspace(-1.5, 1.5, 21))
    for _ in range(iters):
        for k in range(K):
            sc = [f1_score(yy, (p * np.where(np.arange(K) == k, g, w)).argmax(1), average='macro') for g in grid]
            w[k] = grid[int(np.argmax(sc))]
    return w
for seed in [0, 1]:
    rng = np.random.RandomState(seed); idx = rng.permutation(len(y)); A, B = idx[:len(y)//2], idx[len(y)//2:]
    w1 = tune(oof[A], y[A])
    ws = []
    for b in range(4):
        bs = rng.choice(A, len(A), replace=True); ws.append(np.log(tune(oof[bs], y[bs])))
    wb = np.exp(np.mean(ws, 0))
    f = lambda w: round(f1_score(y[B], (oof[B] * w).argmax(1), average='macro'), 4)
    print(seed, 'raw', f(np.ones(K)), 'single', f(w1), 'bagged', f(wb), 'half-strength', f(np.sqrt(w1)), flush=True)
