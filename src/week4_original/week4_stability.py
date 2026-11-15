"""Descriptive stability across retraining; pairwise observations are dependent."""
import argparse,json,itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata,kendalltau,spearmanr
import matplotlib.pyplot as plt
import week4_shap as s
import week3_models as m

def ranks(x): return rankdata(-x,method='average')
def top(x,k): return set(np.argsort(-x,kind='stable')[:k])
def jaccard(a,b): return len(a&b)/len(a|b)
def kendall_w(values):
    R,n=values.shape; rr=np.array([ranks(x) for x in values]); sums=rr.sum(0)
    ties=sum(sum(int(t)**3-int(t) for t in np.unique(x,return_counts=True)[1]) for x in values)
    den=R**2*(n**3-n)-R*ties
    return float(12*np.sum((sums-R*(n+1)/2)**2)/den) if den else np.nan

def analyze(out,allow_partial=False):
    out=Path(out); p=json.loads((out/'shap_protocol.json').read_text()); E=p['explanation_ids']; F=p['features'];R=p['repeats']; eps=p['direction_zero_threshold']
    expected={f'r{r:02d}_{a}_{b}' for r in range(1,R+1) for a in m.MODELS for b in m.TREATMENTS}
    dirs={x.name for x in (out/'fits').iterdir() if x.is_dir() and not x.name.startswith('.')}
    if dirs!=expected and not allow_partial: raise ValueError(f'Incomplete: {len(dirs&expected)}/{len(expected)}')
    assert dirs<=expected
    root=out/'analysis';root.mkdir(exist_ok=True); records=[];pairs=[];feature_pairs=[];importance=[];summary=[];rep_rows=[];local=[]
    for name in m.MODELS:
        for treat in m.TREATMENTS:
            keys=[f'r{r:02d}_{name}_{treat}' for r in range(1,R+1) if f'r{r:02d}_{name}_{treat}' in dirs]
            if len(keys)<2: continue
            V=[];A=[];meta=[]
            for key in keys:
                d=out/'fits'/key; rec=json.loads((d/'metadata.json').read_text()); assert s.digest(d/'shap.npz')==rec['array_sha256']
                with np.load(d/'shap.npz',allow_pickle=False) as z:
                    assert z['ids'].tolist()==E and z['features'].tolist()==F
                    v=z['signed']; a=z['abs_encoded']; assert v.shape==a.shape==(len(E),len(F))
                    V.append(v);A.append(a);meta.append(rec);records.append(rec)
                    imp=np.abs(v).mean(0); alt=a.mean(0)
                    for j,f in enumerate(F): importance.append(dict(model=name,treatment=treat,replicate=rec['replicate'],feature=f,mean_abs_grouped=imp[j],mean_sum_abs_encoded=alt[j],rank=ranks(imp)[j],alternative_rank=ranks(alt)[j]))
                    # Fixed first explanation observation: not cherry-picked.
                    for j,f in enumerate(F):local.append(dict(model=name,treatment=treat,replicate=rec['replicate'],id=E[0],feature=f,shap=float(v[0,j]),base=float(z['base'][0]),probability=float(z['probability'][0])))
            V=np.stack(V); A=np.stack(A); I=np.abs(V).mean(1); alt=A.mean(1); half=np.abs(V[:,:max(1,len(E)//2),:]).mean(1); n=len(V); start=len(pairs)
            signs=np.where(np.abs(V)<=eps,0,np.sign(V)).astype(np.int8)
            for i,j in itertools.combinations(range(n),2):
                tau=kendalltau(I[i],I[j],variant='b').statistic
                agree=signs[i]==signs[j]; active=(signs[i]!=0)|(signs[j]!=0)
                direction=float(agree[active].mean()) if active.any() else np.nan
                row=dict(model=name,treatment=treat,replicate_a=meta[i]['replicate'],replicate_b=meta[j]['replicate'],top3_jaccard=jaccard(top(I[i],3),top(I[j],3)),top1_agreement=float(top(I[i],1)==top(I[j],1)),kendall_tau_b=float(tau),direction_agreement=direction,active_fraction=float(active.mean()),alternative_top3_jaccard=jaccard(top(alt[i],3),top(alt[j],3)),half_sample_top3_jaccard=jaccard(top(half[i],3),top(half[j],3)))
                pairs.append(row)
                for f,k in zip(F,range(len(F))):
                    mask=active[:,k]; feature_pairs.append(dict(model=name,treatment=treat,replicate_a=meta[i]['replicate'],replicate_b=meta[j]['replicate'],feature=f,direction_agreement=float(agree[:,k][mask].mean()) if mask.any() else np.nan,active_fraction=float(mask.mean())))
            g=pd.DataFrame(pairs[start:]); g['half_minus_full_jaccard']=g.half_sample_top3_jaccard-g.top3_jaccard; row=dict(model=name,treatment=treat,n_replicates=n,n_pairs=len(g),kendall_W=kendall_w(I),mean_AP=float(np.mean([x['AP'] for x in meta])),mean_Lift=float(np.mean([x['Lift_at_10pct'] for x in meta])),aggregation_top3_mean=float(np.mean([jaccard(top(x,3),top(y,3)) for x,y in zip(I,alt)])),output_scale=meta[0]['output_scale'])
            for metric in ['top3_jaccard','top1_agreement','kendall_tau_b','direction_agreement','active_fraction','alternative_top3_jaccard','half_sample_top3_jaccard','half_minus_full_jaccard']:
                row[metric+'_mean']=g[metric].mean();row[metric+'_sd']=g[metric].std();row[metric+'_p025']=g[metric].quantile(.025);row[metric+'_p975']=g[metric].quantile(.975)
            summary.append(row)
            for rec in meta:
                h=g[(g.replicate_a==rec['replicate'])|(g.replicate_b==rec['replicate'])];rep_rows.append(dict(model=name,treatment=treat,replicate=rec['replicate'],AP=rec['AP'],mean_top3_agreement=h.top3_jaccard.mean()))
            # Global feature importance, within configuration only.
            order=np.argsort(I.mean(0));fig,ax=plt.subplots(figsize=(8,5));ax.barh(np.array(F)[order],I.mean(0)[order],xerr=I.std(0,ddof=1)[order]);ax.set_xlabel('Mean |grouped SHAP| ('+meta[0]['output_scale']+')');ax.set_title(f'{name} / {treat} — mean and SD across {n} fits');fig.tight_layout();fig.savefig(root/f'importance_{name}_{treat}.png',dpi=180);plt.close(fig)
            # Beeswarm for first completed replicate, with original categorical labels not encoded as continuous colors.
            fig,ax=plt.subplots(figsize=(8,5));rng=np.random.default_rng(2026); o=np.argsort(I[0]);
            for yi,k in enumerate(o):ax.scatter(V[0,:,k],yi+rng.uniform(-.23,.23,len(E)),s=3,alpha=.2)
            ax.axvline(0,color='gray',lw=1);ax.set_yticks(range(len(F)),np.array(F)[o]);ax.set_xlabel('Grouped SHAP ('+meta[0]['output_scale']+')');ax.set_title(f'{name} / {treat} — replicate {meta[0]["replicate"]}');fig.tight_layout();fig.savefig(root/f'beeswarm_{name}_{treat}.png',dpi=180);plt.close(fig)
            fig,ax=plt.subplots(figsize=(8,5));v=V[0,0];o=np.argsort(np.abs(v));ax.barh(np.array(F)[o],v[o]);ax.axvline(0,color='gray');ax.set_xlabel('Signed contribution ('+meta[0]['output_scale']+')');ax.set_title(f'{name} / {treat} — fixed observation {E[0]}');fig.tight_layout();fig.savefig(root/f'local_{name}_{treat}.png',dpi=180);plt.close(fig)
            with np.load(out/'fits'/keys[0]/'shap.npz',allow_pickle=False) as z: base=float(z['base'][0]); probability=float(z['probability'][0])
            o=np.argsort(-np.abs(v),kind='stable'); starts=base+np.r_[0,np.cumsum(v[o])[:-1]]; ends=starts+v[o]
            fig,ax=plt.subplots(figsize=(9,6)); ax.barh(np.arange(len(F)),np.abs(v[o]),left=np.minimum(starts,ends),color=np.where(v[o]>=0,'#B5464F','#386D9D')); ax.set_yticks(np.arange(len(F)),np.array(F)[o]);ax.invert_yaxis();ax.axvline(base,ls='--',color='gray',label=f'Base: {base:.3f}');ax.axvline(base+v.sum(),color='black',label=f'Output: {base+v.sum():.3f}');ax.set_xlabel(meta[0]['output_scale']);ax.set_title(f'{name} / {treat} — fixed observation, p={probability:.3f}');ax.legend();fig.tight_layout();fig.savefig(root/f'waterfall_{name}_{treat}.png',dpi=180);plt.close(fig)
    if not summary: raise ValueError('Need at least two completed replicates per configuration')
    S=pd.DataFrame(summary);P=pd.DataFrame(pairs);I=pd.DataFrame(importance);rep=pd.DataFrame(rep_rows)
    for filename,frame in [('fit_metadata',pd.DataFrame(records)),('feature_importance',I),('pairwise_stability',P),('feature_direction_pairs',pd.DataFrame(feature_pairs)),('stability_summary',S),('replicate_AP_stability',rep),('local_explanations',pd.DataFrame(local))]:frame.to_csv(root/f'{filename}.csv',index=False)
    I.groupby(['model','treatment','feature']).agg(mean_importance=('mean_abs_grouped','mean'),sd_importance=('mean_abs_grouped','std'),mean_rank=('rank','mean'),sd_rank=('rank','std')).reset_index().to_csv(root/'feature_rank_summary.csv',index=False)
    D=pd.DataFrame(feature_pairs);D.groupby(['model','treatment','feature']).agg(direction_agreement=('direction_agreement','mean'),active_fraction=('active_fraction','mean')).reset_index().to_csv(root/'feature_direction_summary.csv',index=False)
    corr=[]
    for (a,b),g in rep.groupby(['model','treatment']):
        rho=spearmanr(g.AP,g.mean_top3_agreement).statistic if len(g)>2 and g.AP.nunique()>1 and g.mean_top3_agreement.nunique()>1 else np.nan
        corr.append(dict(model=a,treatment=b,n=len(g),spearman_AP_stability=rho))
    pd.DataFrame(corr).to_csv(root/'AP_stability_association.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,6));
    for name,g in S.groupby('model'):
        ax.scatter(g.mean_AP,g.top3_jaccard_mean,label=name)
        for _,r in g.iterrows(): ax.annotate(r.treatment,(r.mean_AP,r.top3_jaccard_mean),fontsize=7,xytext=(4,4),textcoords='offset points')
    ax.set(xlabel='Mean AP',ylabel='Mean pairwise top-3 Jaccard',title='Ranking utility versus explanation stability');ax.legend();fig.tight_layout();fig.savefig(root/'AP_vs_stability.png',dpi=180);plt.close(fig)
    # Configuration heatmap with shared 0..1 scale.
    fig,ax=plt.subplots(figsize=(8,4)); t=S.pivot(index='model',columns='treatment',values='top3_jaccard_mean').reindex(index=m.MODELS,columns=m.TREATMENTS);im=ax.imshow(t,vmin=0,vmax=1,aspect='auto');ax.set_xticks(range(len(t.columns)),t.columns,rotation=20);ax.set_yticks(range(len(t.index)),t.index)
    for i in range(len(t.index)):
        for j in range(len(t.columns)):
            if np.isfinite(t.iloc[i,j]):ax.text(j,i,f'{t.iloc[i,j]:.3f}',ha='center',va='center',color='white' if t.iloc[i,j]<.55 else 'black')
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(root/'top3_jaccard_heatmap.png',dpi=180);plt.close(fig)
    (root/'analysis_status.json').write_text(json.dumps(dict(completed=len(dirs),expected=len(expected),partial=dirs!=expected,evaluation=p['evaluation'],interpretation='Descriptive only; pairs and replicates are dependent; fixed top-k tie break by feature order; signs exclude both-zero pairs; no causal claims.'),indent=2))
    print(S[['model','treatment','n_replicates','mean_AP','top3_jaccard_mean','kendall_W']].to_string(index=False))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--allow-partial',action='store_true');analyze(**vars(a.parse_args()))
