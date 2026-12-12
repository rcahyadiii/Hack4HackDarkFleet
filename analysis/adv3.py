import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
exec(open('src/pipeline.py').read().split("SO = int(")[0]); X, XB = FA[feats], FB[feats]
Xd=pd.concat([X,XB]); yd=np.r_[np.zeros(len(X)),np.ones(len(XB))]
cols=list(X.columns); dropped=[]
for it in range(20):
    m=lgb.LGBMClassifier(n_estimators=80,num_leaves=15,verbose=-1,subsample=0.5,subsample_freq=1)
    p=cross_val_predict(m,Xd[cols],yd,cv=3,method='predict_proba')[:,1]; auc=roc_auc_score(yd,p)
    m.fit(Xd[cols],yd); top=pd.Series(m.booster_.feature_importance('gain'),index=cols).idxmax()
    print(it, round(auc,4), 'drop', top, flush=True)
    if auc<0.8: break
    cols.remove(top); dropped.append(top)
print(dropped)
