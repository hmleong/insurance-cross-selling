"""Training-only categorical association diagnostic; descriptive, not causal."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import chi2_contingency
import matplotlib.pyplot as plt
import week3_models as m
import week4_shap as s

def cramers_v(a,b):
    t=pd.crosstab(a,b);n=t.to_numpy().sum();r,k=t.shape
    if min(r,k)<2 or n<=1:return np.nan
    phi=chi2_contingency(t,correction=False)[0]/n
    den=min(r-1-(r-1)**2/(n-1),k-1-(k-1)**2/(n-1))
    return np.sqrt(max(0,phi-(r-1)*(k-1)/(n-1))/den) if den>0 else np.nan

def run(data,week2,week3,out):
    data,week2,week3,out=map(Path,(data,week2,week3,out));p=json.loads((week3/'protocol.json').read_text())
    assert s.digest(data)==p['dataset_sha256'];assert s.digest(week2/'week3_config_candidate.json')==p['config_sha256']
    ids=pd.read_csv(week2/'train_ids.csv').id;ev=pd.read_csv(week3/'evaluation_ids.csv').id
    assert ids.is_unique and not set(ids)&set(ev)
    df=pd.read_csv(data).set_index('id',verify_integrity=True).loc[ids];V=pd.DataFrame(np.eye(len(m.CAT)),index=m.CAT,columns=m.CAT)
    for i,a in enumerate(m.CAT):
        for b in m.CAT[i+1:]:V.loc[a,b]=V.loc[b,a]=cramers_v(df[a],df[b])
    root=out/'analysis';root.mkdir(parents=True,exist_ok=True);V.to_csv(root/'cramers_v.csv')
    fig,ax=plt.subplots(figsize=(9,7));im=ax.imshow(V,vmin=0,vmax=1);ax.set_xticks(range(len(V)),V.columns,rotation=45,ha='right');ax.set_yticks(range(len(V)),V.index)
    for i in range(len(V)):
        for j in range(len(V)):ax.text(j,i,f'{V.iloc[i,j]:.2f}',ha='center',va='center',color='white' if V.iloc[i,j]<.55 else 'black',fontsize=8)
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(root/'cramers_v.png',dpi=180);plt.close(fig)
    rank=pd.read_csv(root/'feature_rank_summary.csv');max_v={a:V.loc[a].drop(a).max() for a in m.CAT};partners={a:V.loc[a].drop(a).idxmax() for a in m.CAT}
    rank=rank[rank.feature.isin(m.CAT)].copy();rank['max_cramers_v']=rank.feature.map(max_v);rank['strongest_categorical_partner']=rank.feature.map(partners);rank.to_csv(root/'rank_instability_association.csv',index=False)
if __name__=='__main__':
    a=argparse.ArgumentParser();[a.add_argument('--'+x,required=True) for x in ['data','week2','week3','out']];run(**vars(a.parse_args()))
