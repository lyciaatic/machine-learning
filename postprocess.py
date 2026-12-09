from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def main():
    r=Path('outputs_exploratory')
    tp=pd.read_csv(r/'test_predictions.csv')
    targetp=pd.read_csv(r/'target_predictions.csv')
    for split in ['calibration','test']:
        targetp[(targetp.split==split)&(targetp.training_target=='demand')].to_csv(r/f'corrected_target_{split}_predictions.csv',index=False)
    # Use first 28 available training dates, never holdout dates.
    a=pd.read_csv('sample_train.csv',parse_dates=['dt'])
    early=a[a.dt.between('2024-04-11','2024-05-08')].copy()
    early['stocked_out']=early.stockout_hours.gt(0)
    freq=early.groupby(['store_id','product_id']).stocked_out.mean().rename('historical_stockout_freq').reset_index()
    freq['stockout_group']=pd.qcut(freq.historical_stockout_freq,3,labels=['Low','Medium','High'])
    freq.to_csv(r/'historical_stockout_groups.csv',index=False)
    sub=tp[(tp.model=='RF')&tp.eligible].merge(freq,on=['store_id','product_id'],validate='many_to_one')
    rows=[]
    for (f,group),z in sub.groupby(['feature_set','stockout_group'],observed=True):
        rows.append({'feature_set':f,'stockout_group':group,'MAE':(z.sales-z.pred).abs().mean(),'WAPE_pct':100*(z.sales-z.pred).abs().sum()/z.sales.sum(),'n':len(z),'series':z[['store_id','product_id']].drop_duplicates().shape[0]})
    pd.DataFrame(rows).to_csv(r/'H1_stockout_subgroups.csv',index=False)
    rows=[]
    for f1,f2 in [('F1','F2'),('F2','F3'),('F1','F3')]:
        x=tp[(tp.model=='RF')&(tp.feature_set==f1)&tp.eligible][['store_id','product_id','dt','sales','pred']]
        y=tp[(tp.model=='RF')&(tp.feature_set==f2)&tp.eligible][['store_id','product_id','dt','pred']]
        z=x.merge(y,on=['store_id','product_id','dt'],validate='one_to_one',suffixes=('_a','_b'))
        z['delta']=abs(z.sales-z.pred_a)-abs(z.sales-z.pred_b)
        g=z.groupby('store_id').delta.agg(['sum','size']).to_numpy()
        rng=np.random.default_rng(42);ix=rng.integers(0,len(g),size=(2000,len(g)));v=g[ix,0].sum(1)/g[ix,1].sum(1)
        rows.append({'contrast':f'{f1} - {f2}','MAE_delta':z.delta.mean(),'CI_low':np.quantile(v,.025),'CI_high':np.quantile(v,.975),'n':len(z),'stores':len(g)})
    pd.DataFrame(rows).to_csv(r/'H1_all_contrasts.csv',index=False)
    figdir=r/'figures';figdir.mkdir(exist_ok=True)
    t=pd.read_csv(r/'test_metrics.csv')
    v=t[(t.features=='F3')|t.model.isin(['Naive','Seasonal Naive','Moving Average'])].sort_values('MAE')
    fig,ax=plt.subplots(figsize=(8,4.5));ax.barh(v.model,v.MAE);ax.invert_yaxis();ax.set_xlabel('MAE (lower is better)');ax.set_title('Next-day forecasting: holdout benchmark')
    for j,mae in enumerate(v.MAE):ax.text(mae+.004,j,f'{mae:.3f}',va='center')
    ax.set_xlim(0,v.MAE.max()*1.15);fig.tight_layout();fig.savefig(figdir/'benchmark.png',dpi=180);plt.close(fig)
    x=t[t.model.isin(['RF','Ridge'])].pivot(index='features',columns='model',values='MAE').reindex(['F1','F2','F3'])
    ax=x.plot.bar(rot=0,figsize=(7,4.5));ax.set_ylabel('MAE');ax.set_title('H1: nested feature ablation');ax.figure.tight_layout();ax.figure.savefig(figdir/'ablation.png',dpi=180);plt.close(ax.figure)
    q=pd.read_csv(r/'target_comparison.csv').query("split=='test'")
    fig,ax=plt.subplots(figsize=(6,4));ax.bar(q.training_target,q.below_observed_sales_pct);ax.set_ylabel('% of stockout days with forecast < observed sales');ax.set_title('Training-label comparison: observable shortfall risk');fig.tight_layout();fig.savefig(figdir/'target_shortfall.png',dpi=180);plt.close(fig)
if __name__=='__main__':
    main()
