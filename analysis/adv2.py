import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
src=open('src/pipeline.py').read().split("SO = int(")[0]
exec(src); X, XB = FA[feats], FB[feats]
Xd=pd.concat([X,XB]); yd=np.r_[np.zeros(len(X)),np.ones(len(XB))]
r={}
for c in X.columns:
    v=Xd[c]
    if str(v.dtype)=='category': v=v.cat.codes
    a=roc_auc_score(yd,v.fillna(-999).astype(float)); r[c]=max(a,1-a)
r=pd.Series(r).sort_values(ascending=False); print(r.head(25).round(3).to_string())
m=lgb.LGBMClassifier(n_estimators=100,verbose=-1).fit(Xd,yd)
print(pd.Series(m.booster_.feature_importance('gain'),index=X.columns).sort_values(ascending=False).head(15).round(0).to_string())
p=cross_val_predict(lgb.LGBMClassifier(n_estimators=100,verbose=-1),Xd,yd,cv=3,method='predict_proba')[:,1]
print('multivariate AUC',round(roc_auc_score(yd,p),4))
