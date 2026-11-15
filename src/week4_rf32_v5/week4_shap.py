"""Explain saved Week 3 pipelines; no training or resampling at inference."""
import argparse, hashlib, json, os, time, tempfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import shap
from scipy.special import expit
from catboost import Pool
import week3_models as m

def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def atomic_json(p,x):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(x,indent=2,allow_nan=False)); os.replace(tmp,p)
def dense(x): return np.asarray(x.toarray() if hasattr(x,'toarray') else x,dtype=np.float64)
def transformed(pipe,frame):
    x=pipe.named_steps['prep'].transform(pipe.named_steps['raw'].transform(frame[m.FEATURES]))
    # XGBoost treats absent sparse entries as missing, not as numeric zero.
    # Preserve explicit stored zeros and represent only absent entries as NaN.
    if isinstance(pipe.named_steps['model'],m.XGBClassifier) and hasattr(x,'tocoo'):
        c=x.tocoo(); z=np.full(c.shape,np.nan,dtype=np.float64); z[c.row,c.col]=c.data; return z
    return dense(x)
def groups(pipe):
    prep=pipe.named_steps['prep']; enc=prep.named_transformers_['cat']
    assert enc.drop is None and enc.min_frequency is None and enc.max_categories is None
    return np.array(list(range(len(m.NUM)))+[len(m.NUM)+j for j,c in enumerate(enc.categories_) for _ in c],dtype=int)
def aggregate(v,g):
    assert v.ndim==2 and v.shape[1]==len(g)
    return np.column_stack([v[:,g==i].sum(axis=1) for i in range(len(m.FEATURES))])
def explain(pipe,name,X,B,batch=128):
    model=pipe.named_steps['model']; g=groups(pipe)
    assert X.shape[1]==B.shape[1]==len(g)
    if name == "RF":
       X = np.ascontiguousarray(X, dtype=np.float32)
       B = np.ascontiguousarray(B, dtype=np.float32)
    assert list(model.classes_) == [0, 1]
    if name=='LR':
        masker=shap.maskers.Independent(B,max_samples=len(B))
        ex=shap.LinearExplainer(model,masker)
        output='log_odds'; method='LinearSHAP_independent'
    elif name=='CatBoost':
        # CatBoost requires labels in Pool for this API; fixed dummy labels are not used as targets for raw-margin explanations.
        ref=Pool(B,label=np.arange(len(B))%2); output='raw_margin'; method='CatBoost_IndependentTreeSHAP'
    else:
        masker=shap.maskers.Independent(B,max_samples=len(B))
        ex=shap.TreeExplainer(model,data=masker,feature_perturbation='interventional',model_output='raw')
        assert len(ex.data)==len(B), 'Background was silently reduced'
        output='probability' if name=='RF' else 'raw_margin'; method='TreeSHAP_interventional'
    signed=[]; abs_encoded=[]; bases=[]; errors=[]
    for start in range(0,len(X),batch):
        z=X[start:start+batch]
        print(f'{name}: batch {start//batch+1}/{(len(X)+batch-1)//batch} starting ({start}/{len(X)} rows completed)',flush=True)
        if name=='CatBoost':
            a=np.asarray(model.get_feature_importance(Pool(z,label=np.arange(len(z))%2),type='ShapValues',reference_data=ref,thread_count=m.THREADS))
            v,b=a[:,:-1],a[:,-1]
            target=np.asarray(model.predict(z,prediction_type='RawFormulaVal')).reshape(-1)
        else:
            e=ex(z,check_additivity=False) if name!='LR' else ex(z)
            v=np.asarray(e.values); b=np.asarray(e.base_values)
            if name=='RF':
                if v.ndim!=3 or v.shape[-1]!=2: raise ValueError(f'Unexpected RF SHAP shape {v.shape}')
                v=v[:,:,1]; b=b[:,1] if b.ndim==2 else b[1]
                target=model.predict_proba(z)[:,1]
            elif name=='LR': target=model.decision_function(z)
            else: target=model.predict(z,output_margin=True)
        b=np.broadcast_to(np.asarray(b).reshape(-1),(len(z),)).copy()
        assert np.isfinite(v).all() and np.isfinite(b).all()
        agg=aggregate(v,g); err=np.abs(b+agg.sum(axis=1)-target)
        if not np.allclose(b+v.sum(axis=1),target,atol=2e-4,rtol=2e-4): raise ValueError(f'{name} SHAP additivity failed: {err.max()}')
        if not np.allclose(agg.sum(axis=1),v.sum(axis=1),atol=1e-10,rtol=1e-10): raise ValueError('Aggregation conservation failed')
        signed.append(agg); abs_encoded.append(aggregate(np.abs(v),g)); bases.append(b); errors.append(err)
        print(f'{name}: {min(start+batch,len(X))}/{len(X)} rows completed',flush=True)
    return np.concatenate(signed),np.concatenate(abs_encoded),np.concatenate(bases),float(np.concatenate(errors).max()),output,method

def run(data,week3,out,start=1,end=None,batch=128,threads=4,model=None):
    if model is not None and model not in m.MODELS: raise ValueError(f"Unknown model: {model}")
    data,week3,out=map(Path,(data,week3,out)); p=week3/'protocol.json'; protocol=json.loads(p.read_text())
    assert digest(data)==protocol['dataset_sha256']
    assert digest(Path(__file__).with_name('week3_models.py'))==protocol['source_sha256']['week3_models.py']
    import platform, sklearn, imblearn, xgboost, catboost
    current=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,imblearn=imblearn.__version__,xgboost=xgboost.__version__,catboost=catboost.__version__)
    assert current==protocol['versions'], 'Reproduce Week 3 environment before loading models'
    R=protocol['repeats']; end=R if end is None else end
    assert 1<=start<=end<=R and batch>0
    assert (protocol['mode'],protocol['evaluation'],R) in [('full','test',30),('smoke','validation',2)]
    m.THREADS=max(1,min(8,threads)); df=pd.read_csv(data).set_index('id',verify_integrity=True)
    for c in m.CAT: df[c]=df[c].astype(str)
    E=protocol['explanation_ids']; B=protocol['background_ids']; ev=pd.read_csv(week3/'evaluation_ids.csv')
    assert len(E)==len(set(E)) and len(B)==len(set(B)) and not set(E)&set(B)
    assert E==pd.read_csv(week3/'shap_explanation_ids.csv').id.tolist() and B==pd.read_csv(week3/'shap_background_ids.csv').id.tolist()
    assert set(E)<=set(ev.id) and not set(B)&set(ev.id)
    if R==30: assert len(E)==5000 and len(B)==500
    out.mkdir(parents=True,exist_ok=True); root=out/'fits';root.mkdir(exist_ok=True)
    manifest={'week3_protocol_sha256':digest(p),'source_sha256':digest(Path(__file__)),'shap_version':shap.__version__,'versions':current,'repeats':R,'evaluation':protocol['evaluation'],'explanation_ids':E,'background_ids':B,'features':m.FEATURES,'threads':m.THREADS,'batch':batch,'aggregation':'sum signed encoded SHAP then mean absolute; alternative sum absolute for diagnostic','direction_zero_threshold':1e-8}
    mp=out/'shap_protocol.json'
    if mp.exists(): assert json.loads(mp.read_text())==manifest,'Week 4 protocol changed; use new directory'
    else: atomic_json(mp,manifest)
    positions=pd.Series(np.arange(len(ev)),index=ev.id).loc[E].to_numpy()
    for r in range(start,end+1):
        ids=np.load(week3/f'replicate_{r:02d}_ids.npy',allow_pickle=False)
        assert not set(ids)&set(ev.id)
        for name in m.MODELS:
            if model is not None and name != model: continue
            for treatment in m.TREATMENTS:
                key=f'r{r:02d}_{name}_{treatment}'; src=week3/'fits'/key; dest=root/key
                record=json.loads((src/'metrics.json').read_text()); assert (record['replicate'],record['model'],record['treatment'])==(r,name,treatment)
                for f,h in record['artifact_sha256'].items(): assert digest(src/f)==h
                if dest.exists():
                    old=json.loads((dest/'metadata.json').read_text()); assert old['model_sha256']==digest(src/'pipeline.joblib') and old['array_sha256']==digest(dest/'shap.npz')
                    print('Skip',key,flush=True);continue
                print("START",key,flush=True)
                pipe=joblib.load(src/'pipeline.joblib'); X=transformed(pipe,df.loc[E]); bg=transformed(pipe,df.loc[B]); t=time.perf_counter()
                v,a,b,err,scale,method=explain(pipe,name,X,bg,batch)
                prob=m.predict_positive(pipe,df.loc[E,m.FEATURES]); saved=np.load(src/'probabilities.npy',allow_pickle=False)[positions]
                assert np.allclose(prob,saved,atol=1e-7,rtol=1e-6),'Saved predictions mismatch'
                assert np.allclose(b+v.sum(1) if name=='RF' else expit(b+v.sum(1)),prob,atol=2e-4,rtol=2e-4),'SHAP output does not reconstruct positive probability'
                temp=Path(tempfile.mkdtemp(prefix='.partial_',dir=root))
                try:
                    np.savez_compressed(temp/'shap.npz',signed=v,abs_encoded=a,base=b,probability=prob,ids=np.asarray(E),features=np.asarray(m.FEATURES))
                    atomic_json(temp/'metadata.json',dict(replicate=r,model=name,treatment=treatment,AP=record['AP'],Lift_at_10pct=record['Lift_at_10pct'],output_scale=scale,method=method,max_additivity_error=err,seconds=time.perf_counter()-t,model_sha256=digest(src/'pipeline.joblib'),array_sha256=digest(temp/'shap.npz')))
                    os.replace(temp,dest)
                except Exception: shutil.rmtree(temp,ignore_errors=True);raise
                print(key,method,'max error',err,'seconds',round(time.perf_counter()-t,1),flush=True)
                del pipe,X,bg,v,a,b
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--data',required=True);a.add_argument('--week3',required=True);a.add_argument('--out',required=True);a.add_argument('--start',type=int,default=1);a.add_argument('--end',type=int);a.add_argument('--batch',type=int,default=128);a.add_argument('--threads',type=int,default=4);a.add_argument('--model',choices=list(m.MODELS),default=None);run(**vars(a.parse_args()))
