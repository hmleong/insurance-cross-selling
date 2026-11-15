"""Week 3 shared model factory; copied from regenerated Week 2 cell 6."""
import os
import numpy as np
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, precision_recall_curve, auc
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTENC
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
SEED=2026
NUM=['Age','Annual_Premium','Vintage']
CAT=['Gender','Driving_License','Region_Code','Previously_Insured','Vehicle_Age','Vehicle_Damage','Policy_Sales_Channel']
FEATURES=NUM+CAT
MODELS=['LR','RF','XGB','CatBoost']
TREATMENTS=['none','class_weight','undersample','SMOTENC']
TOP_K=.10
THREADS=min(8,os.cpu_count() or 1)

def encode_raw(treatment):
    return ColumnTransformer([('num',StandardScaler() if treatment=='SMOTENC' else 'passthrough',NUM),('cat',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1),CAT)],sparse_threshold=0)

def encode_model(name):
    return ColumnTransformer([('num',StandardScaler() if name=='LR' else 'passthrough',list(range(len(NUM)))),
                              ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=True),list(range(len(NUM),len(FEATURES))))],sparse_threshold=1.0)

def classifier(name,params,weighted,pos_ratio,seed):
    p=dict(params)
    if name=='LR':return LogisticRegression(**p,class_weight='balanced' if weighted else None,random_state=seed,max_iter=700)
    if name=='RF':return RandomForestClassifier(**p,class_weight='balanced' if weighted else None,random_state=seed,n_jobs=THREADS)
    if name=='XGB':return XGBClassifier(**p,scale_pos_weight=float(pos_ratio) if weighted else 1.0,
                                        tree_method='hist',eval_metric='logloss',random_state=seed,n_jobs=THREADS)
    if name=='CatBoost':return CatBoostClassifier(**p,auto_class_weights='Balanced' if weighted else None,
                loss_function='Logloss',random_seed=seed,thread_count=THREADS,verbose=False,allow_writing_files=False)
    raise ValueError(name)

def build_pipeline(name,treatment,params,y_train,seed=SEED):
    assert treatment in TREATMENTS
    y=np.asarray(y_train)
    pos=int(y.sum());neg=int((1-y).sum())
    assert pos>=2 and neg>=2
    steps=[('raw',encode_raw(treatment))]
    if treatment=='undersample': steps.append(('sampler',RandomUnderSampler(sampling_strategy=1.0,random_state=seed)))
    elif treatment=='SMOTENC': steps.append(('sampler',SMOTENC(categorical_features=list(range(len(NUM),len(FEATURES))),
                    sampling_strategy=1.0,random_state=seed,k_neighbors=5)))
    steps.extend([('prep',encode_model(name)),('model',classifier(name,params,treatment=='class_weight',neg/pos,seed))])
    return ImbPipeline(steps)

def evaluate(y,p,k=TOP_K):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
    assert len(y)==len(p) and len(np.unique(y))==2 and np.isfinite(p).all()
    assert np.min(p)>=0 and np.max(p)<=1
    n=max(1,int(np.ceil(len(y)*k)));top=np.argsort(-p,kind='stable')[:n]
    precision,recall,_=precision_recall_curve(y,p)
    prec=float(y[top].mean());base=float(y.mean())
    return {'AP':float(average_precision_score(y,p)), 'PR_AUC_trapezoid':float(auc(recall,precision)),
            'ROC_AUC':float(roc_auc_score(y,p)),'Precision_at_10pct':prec,
            'Recall_at_10pct':float(y[top].sum()/y.sum()),'Lift_at_10pct':float(prec/base),
            'Brier':float(brier_score_loss(y,p))}
assert evaluate([1,0,1,0],[.9,.1,.8,.2],.5)['Precision_at_10pct']==1.0
def predict_positive(pipe, X):
    """Apply fitted transforms, skip training-only sampler, call fitted classifier.
    Avoids CatBoost/sklearn tag incompatibilities in imblearn predict_proba.
    Equivalent to inference through the Week 2 pipeline, not a change to fitting.
    """
    raw=pipe.named_steps['raw'].transform(X)
    encoded=pipe.named_steps['prep'].transform(raw)
    model=pipe.named_steps['model']
    assert np.array_equal(model.classes_,[0,1])
    return model.predict_proba(encoded)[:,1]
