"""Consolidate completed fit records; final analysis requires every planned fit."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from week3_models import MODELS,TREATMENTS
from week3_run import digest

METRICS=['AP','PR_AUC_trapezoid','ROC_AUC','Precision_at_10pct','Recall_at_10pct','Lift_at_10pct','Brier','calibration_intercept','calibration_slope','fit_seconds','predict_seconds']
def analyze(out):
    out=Path(out); protocol=json.loads((out/'protocol.json').read_text()); R=protocol['repeats']; rows=[]; curves=[]
    for path in sorted((out/'fits').glob('r*/metrics.json')):
        row=json.loads(path.read_text()); curve=row.pop('calibration_curve'); hashes=row.pop('artifact_sha256')
        for f,h in hashes.items(): assert digest(path.parent/f)==h, f'Corrupt artifact {path.parent/f}'
        curves.extend(dict(replicate=row['replicate'],model=row['model'],treatment=row['treatment'],**c) for c in curve); rows.append(row)
    df=pd.DataFrame(rows); expected={(r,a,b) for r in range(1,R+1) for a in MODELS for b in TREATMENTS}
    assert len(df)==len(expected) and set(map(tuple,df[['replicate','model','treatment']].to_numpy()))==expected, 'Incomplete experiment; resume training before final analysis.'
    assert np.isfinite(df[METRICS]).all().all() and df.evaluation.eq(protocol['evaluation']).all()
    df.to_csv(out/'full_results.csv',index=False)
    summary=df.groupby(['model','treatment'])[METRICS].agg(['mean','std','median','min','max']); summary.columns=['_'.join(x) for x in summary.columns]; summary.reset_index().to_csv(out/'configuration_summary.csv',index=False)
    # RQ1: paired model comparisons within each treatment, against LR.
    # RQ2: paired treatment comparisons within each model, against none.
    deltas=[]
    for metric in ['AP','Lift_at_10pct','Brier']:
        for treatment,g in df.groupby('treatment'):
            w=g.pivot(index='replicate',columns='model',values=metric)
            for name in MODELS[1:]:
                deltas.extend(dict(question='RQ1',model=name,treatment=treatment,reference='LR',metric=metric,replicate=int(r),difference=float(v)) for r,v in (w[name]-w['LR']).items())
        for name,g in df.groupby('model'):
            w=g.pivot(index='replicate',columns='treatment',values=metric)
            for treatment in TREATMENTS[1:]:
                deltas.extend(dict(question='RQ2',model=name,treatment=treatment,reference='none',metric=metric,replicate=int(r),difference=float(v)) for r,v in (w[treatment]-w['none']).items())
    d=pd.DataFrame(deltas); d.to_csv(out/'paired_differences.csv',index=False)
    d.groupby(['question','model','treatment','reference','metric']).difference.agg(n='size',mean='mean',sd='std',median='median',p025=lambda x:x.quantile(.025),p975=lambda x:x.quantile(.975),positive_fraction=lambda x:(x>0).mean()).reset_index().to_csv(out/'paired_summary.csv',index=False)
    cal=pd.DataFrame(curves); cal.to_csv(out/'calibration_curves.csv',index=False)
    df[['replicate','model','treatment','calibration_intercept','joint_intercept','calibration_slope','calibration_converged']].to_csv(out/'calibration_diagnostics.csv',index=False)
    for metric in ['AP','Lift_at_10pct','Brier']:
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for ax,name in zip(axes.flat,MODELS):
            g=df[df.model==name]; ax.boxplot([g[g.treatment==t][metric] for t in TREATMENTS],labels=TREATMENTS); ax.set_title(name); ax.set_ylabel(metric); ax.tick_params(axis='x',rotation=15)
        fig.suptitle(f'{protocol["evaluation"]}: {metric} across {R} retraining replicates'); fig.tight_layout(); fig.savefig(out/f'{metric}_boxplots.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for ax,name in zip(axes.flat,MODELS):
        for treatment in TREATMENTS:
            g=cal[(cal.model==name)&(cal.treatment==treatment)]
            for r,h in g.groupby('replicate'): ax.plot(h.predicted,h.observed,alpha=.10,color=f'C{TREATMENTS.index(treatment)}')
            h=g[g.replicate==1]; ax.plot(h.predicted,h.observed,marker='o',label=treatment,color=f'C{TREATMENTS.index(treatment)}')
        ax.plot([0,1],[0,1],'k--'); ax.set(title=name,xlabel='Mean predicted probability',ylabel='Observed response rate'); ax.legend(fontsize=8)
    fig.suptitle('Reliability: all replicates (faint), replicate 1 (highlighted)'); fig.tight_layout(); fig.savefig(out/'reliability.png',dpi=180); plt.close(fig)
    print(summary[['AP_mean','AP_std','Lift_at_10pct_mean','Brier_mean','fit_seconds_mean']].round(5).to_string())
    print('Calibration optimizer failures:',int((~df.calibration_converged).sum()))
    print('Paired percentiles are descriptive, not population confidence intervals. No test-based reselection.')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); analyze(p.parse_args().out)
