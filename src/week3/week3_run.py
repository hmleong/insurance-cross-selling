"""Resumable Week 3 experiment. Run --help for arguments."""
import argparse, hashlib, json, os, platform, time, shutil, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import joblib, sklearn, imblearn, xgboost, catboost
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.calibration import calibration_curve
from scipy.special import expit, logit
from scipy.optimize import brentq, minimize
import week3_models as m


def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); os.replace(tmp,path)

def versions():
    return dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,imblearn=imblearn.__version__,xgboost=xgboost.__version__,catboost=catboost.__version__)

def calibration(y,p):
    z=logit(np.clip(p,1e-6,1-1e-6)); y=np.asarray(y)
    a=brentq(lambda a: np.mean(expit(a+z)-y),-50,50)
    def fun(b):
        eta=b[0]+b[1]*z
        return np.mean(np.logaddexp(0,eta)-y*eta)
    def jac(b):
        e=expit(b[0]+b[1]*z)-y
        return np.array([e.mean(),np.mean(e*z)])
    opt=minimize(fun,[0.,1.],jac=jac,method='BFGS',options={'gtol':1e-8})
    obs,pred=calibration_curve(y,p,n_bins=10,strategy='quantile')
    return dict(calibration_intercept=float(a),joint_intercept=float(opt.x[0]),calibration_slope=float(opt.x[1]),calibration_converged=bool(opt.success)),[dict(predicted=float(x),observed=float(v)) for x,v in zip(pred,obs)]

def run(data,week2,out,mode='smoke',approved=False,approval_note='',threads=4,start=1,end=None):
    data,week2,out=map(Path,(data,week2,out)); full=mode=='full'; R=30 if full else 2
    if full and (not approved or not approval_note.strip()): raise ValueError('Full test evaluation requires explicit approval and documented tuning/SMOTENC/SHAP protocol decisions.')
    cfgpath=week2/'week3_config_candidate.json'; cfg=json.loads(cfgpath.read_text())
    assert cfg['dataset_sha256']==digest(data), 'Dataset fingerprint mismatch'
    assert cfg['seed']==cfg['model_seed']==cfg['sampler_seed']==2026
    assert cfg['models']==m.MODELS and cfg['treatments']==m.TREATMENTS and cfg['top_k']==.1
    assert cfg['pilot_repeats']==5, 'Use the completed five-replicate Week 2 outputs'
    assert cfg['retraining_repeats_planned']==30
    assert set(cfg['model_params'])==set(m.MODELS)
    # Check actual Week 2 pilot and selection records, not just candidate JSON.
    pilot=pd.read_csv(week2/'week2_pilot_results.csv'); tuning=pd.read_csv(week2/'tuning_results.csv')
    expected={(r,a,b) for r in range(1,6) for a in m.MODELS for b in m.TREATMENTS}
    assert len(pilot)==80 and set(map(tuple,pilot[['replicate','model','treatment']].to_numpy()))==expected
    assert np.isfinite(pilot[['AP','Brier']]).all().all()
    assert len(tuning)==8 and not tuning.duplicated(['model','candidate']).any()
    for a in m.MODELS:
        g=tuning[tuning.model==a].sort_values(['AP','candidate'],ascending=[False,True]); assert len(g)==2
        assert json.loads(g.iloc[0].params)==cfg['model_params'][a]
    current=versions(); mismatch={k:(v,current.get(k)) for k,v in cfg['versions'].items() if current.get(k)!=v}
    if mismatch: raise RuntimeError(f'Package/environment mismatch with Week 2: {mismatch}. Reproduce environment or rerun Week 2; do not silently mix versions.')
    m.THREADS=max(1,min(8,threads)); df=pd.read_csv(data)
    assert set(df.columns)==set(m.FEATURES+['id','Response']) and df.id.is_unique and not df.isna().any().any()
    assert set(df.Response.unique())=={0,1} and np.isfinite(df[m.NUM].to_numpy(float)).all()
    tv,te=train_test_split(np.arange(len(df)),test_size=.2,random_state=m.SEED,stratify=df.Response)
    tr,va=train_test_split(tv,test_size=.25,random_state=m.SEED,stratify=df.iloc[tv].Response)
    for label,idx in [('train',tr),('validation',va),('test',te)]:
        assert np.array_equal(pd.read_csv(week2/f'{label}_ids.csv').id.to_numpy(),df.iloc[idx].id.to_numpy()), f'{label} IDs/order mismatch'
    assert len(set(tr)|set(va)|set(te))==len(df) and not(set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
    train=df.iloc[tr].copy(); evaldf=df.iloc[te if full else va].copy()
    for c in m.CAT: train[c]=train[c].astype(str); evaldf[c]=evaldf[c].astype(str)
    # Fixed SHAP IDs chosen before scoring. Background from training pool, not necessarily every replicate.
    # Smoke run uses validation IDs and a separate directory; never evaluates test predictions.
    en=5000 if full else min(5000,len(evaldf)-1); bn=500 if full else min(500,len(train)-1)
    def sample(frame,n,seed):
        a,_=train_test_split(frame,train_size=n,random_state=seed,stratify=frame.Response); return a.id.tolist()
    manifest={'mode':mode,'evaluation':'test' if full else 'validation','repeats':R,'config_sha256':digest(cfgpath),'dataset_sha256':digest(data),'versions':current,'threads':m.THREADS,'approval_note':approval_note,'model_seed':2026,'sampler_seed':2026,'explanation_ids':sample(evaldf,en,2526),'background_ids':sample(train,bn,2527),'shap_background_policy':'fixed original training pool; not necessarily present in each fit; never test','shap_output_plan':'positive-class raw margin/log-odds for LR and boosting where supported; RF positive-class probability; verify additivity in Week 4; do not compare absolute attribution magnitudes across output scales; sum signed encoded attributions per original feature before mean absolute aggregation','source_sha256':{x:digest(Path(__file__).with_name(x)) for x in ['week3_run.py','week3_models.py']},'top_k_tie_policy':'stable descending score, original frozen evaluation order (Week 2 policy)'}
    out.mkdir(parents=True,exist_ok=True); frozen=out/'protocol.json'
    if frozen.exists(): assert json.loads(frozen.read_text())==manifest,'Protocol changed: use new output directory'
    else: atomic_json(frozen,manifest)
    pd.DataFrame({'id':manifest['explanation_ids']}).to_csv(out/'shap_explanation_ids.csv',index=False)
    pd.DataFrame({'id':manifest['background_ids']}).to_csv(out/'shap_background_ids.csv',index=False)
    pd.DataFrame({'id':evaldf.id,'Response':evaldf.Response}).to_csv(out/'evaluation_ids.csv',index=False)
    end=R if end is None else end; assert 1<=start<=end<=R
    # Check disk before launch; models may require many GB. Keep durable storage, not ephemeral Colab /content.
    print('Free disk GB:',round(shutil.disk_usage(out).free/1e9,2),flush=True)
    fitroot=out/'fits'; fitroot.mkdir(exist_ok=True)
    for r in range(start,end+1):
        seed=2126+r-1
        loc,_=next(StratifiedShuffleSplit(n_splits=1,train_size=.5,random_state=seed).split(train[m.FEATURES],train.Response))
        sub=train.iloc[loc]; ids=sub.id.to_numpy(); assert set(ids).isdisjoint(evaldf.id)
        rp=out/f'replicate_{r:02d}_ids.npy'
        if rp.exists(): assert np.array_equal(np.load(rp,allow_pickle=False),ids)
        else: np.save(rp,ids,allow_pickle=False)
        for name in m.MODELS:
            for treatment in m.TREATMENTS:
                key=f'r{r:02d}_{name}_{treatment}'; dest=fitroot/key
                if dest.exists():
                    record=json.loads((dest/'metrics.json').read_text()); assert record['replicate']==r and record['model']==name and record['treatment']==treatment
                    for file,h in record['artifact_sha256'].items(): assert digest(dest/file)==h
                    print('Resume: skip',key,flush=True); continue
                temp=Path(tempfile.mkdtemp(prefix='.partial_',dir=fitroot))
                try:
                    pipe=m.build_pipeline(name,treatment,cfg['model_params'][name],sub.Response,seed=2026)
                    t=time.perf_counter(); pipe.fit(sub[m.FEATURES],sub.Response); fit_sec=time.perf_counter()-t
                    t=time.perf_counter(); probs=m.predict_positive(pipe,evaldf[m.FEATURES]); pred_sec=time.perf_counter()-t
                    metrics=m.evaluate(evaldf.Response,probs); diag,curve=calibration(evaldf.Response.to_numpy(),probs)
                    joblib.dump(pipe,temp/'pipeline.joblib',compress=3)
                    np.save(temp/'probabilities.npy',probs,allow_pickle=False)
                    # Verify persisted pipeline round-trip on a small slice before committing.
                    loaded=joblib.load(temp/'pipeline.joblib'); assert np.allclose(m.predict_positive(loaded,evaldf[m.FEATURES].iloc[:20]),probs[:20],atol=1e-8,rtol=1e-6)
                    row=dict(replicate=r,model=name,treatment=treatment,subsample_seed=seed,model_seed=2026,sampler_seed=2026,train_n=len(sub),evaluation_n=len(evaldf),evaluation=manifest['evaluation'],fit_seconds=fit_sec,predict_seconds=pred_sec,**metrics,**diag,calibration_curve=curve,artifact_sha256={f:digest(temp/f) for f in ['pipeline.joblib','probabilities.npy']})
                    atomic_json(temp/'metrics.json',row); os.replace(temp,dest)
                    print(key,'AP',round(metrics['AP'],5),'seconds',round(fit_sec,1),flush=True)
                    del loaded,pipe
                except Exception:
                    shutil.rmtree(temp,ignore_errors=True); raise
    print('Completed fit directories:',len([x for x in fitroot.iterdir() if not x.name.startswith('.')]),'/',R*16)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__); a.add_argument('--data',default='train.csv'); a.add_argument('--week2',default='week2_outputs'); a.add_argument('--out',required=True); a.add_argument('--mode',choices=['smoke','full'],default='smoke'); a.add_argument('--approved',action='store_true'); a.add_argument('--approval-note',default=''); a.add_argument('--threads',type=int,default=4); a.add_argument('--start',type=int,default=1); a.add_argument('--end',type=int); run(**vars(a.parse_args()))
