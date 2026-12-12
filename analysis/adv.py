import pandas as pd, numpy as np, lightgbm as lgb
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
FA=pd.read_parquet('feat_as.parquet').join(pd.read_parquet('feat_extra.parquet'))
FB=pd.read_parquet('feat_bb.parquet').join(pd.read_parquet('feat_extra.parquet'))
drop=['is_test','n_raw_dup','flag','vtype','enc_top_type']
feats=[c for c in FA.columns if c not in drop]
X=pd.concat([FA[feats],FB[feats]]); yy=np.r_[np.zeros(len(FA)),np.ones(len(FB))]
m=lgb.LGBMClassifier(n_estimators=200,learning_rate=0.1,verbose=-1)
p=cross_val_predict(m,X,yy,cv=3,method='predict_proba')[:,1];print('AUC',roc_auc_score(yy,p))
m.fit(X,yy);imp=pd.Series(m.booster_.feature_importance('gain'),index=feats).sort_values(ascending=False)
print(imp.head(25).round(0).to_string())
# per-feature AUC
r={}
for c in feats:
    v=X[c].fillna(-999).values
    a=roc_auc_score(yy,v); r[c]=max(a,1-a)
print(pd.Series(r).sort_values(ascending=False).head(40).round(3).to_string())
print(pd.concat([FA.vtype.value_counts(normalize=True),FB.vtype.value_counts(normalize=True)],axis=1))
