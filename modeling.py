"""Member 3: pilot and final experiments. Run from this folder.
Pilot uses scalar fields; final requires Member 2's feature exports.
"""
from pathlib import Path
import json, time, argparse
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor

KEY=['store_id','product_id']; ID=KEY+['dt']
CATS=['management_group_id','first_category_id','second_category_id','third_category_id']
SEED=42
BOUNDARIES={'train':('2024-04-11','2024-06-04'),'selection':('2024-06-05','2024-06-18'),'calibration':('2024-06-19','2024-06-25'),'test':('2024-06-26','2024-07-02')}

def sample_filter(df,pairs):
    return df.merge(pairs[KEY],on=KEY,how='inner',validate='many_to_one')

def check_panel(d,days):
    assert not d.duplicated(ID).any(), 'Duplicate daily key'
    assert (d.groupby(KEY).size()==days).all(), 'Incomplete series'
    assert d.groupby(KEY).dt.apply(lambda s: (s.sort_values().diff().dropna()==pd.Timedelta(days=1)).all()).all(), 'Date gap'

def make_pilot(raw):
    d=raw.copy();d['dt']=pd.to_datetime(d.dt);d=d.sort_values(ID).reset_index(drop=True)
    check_panel(d,90)
    d['sales']=d.get('sales',d.sale_amount);d['stockout_hours']=d.get('stockout_hours',d.stock_hour6_22_cnt)
    d['weekday']=d.dt.dt.dayofweek;d['is_weekend']=(d.weekday>=5).astype(int)
    g=d.groupby(KEY,sort=False); f1=[]
    for k in (1,2,3,7,14):
        c=f'sales_lag{k}';d[c]=g.sales.shift(k);f1.append(c)
    for w in (7,14,28):
        c=f'sales_mean{w}';d[c]=g.sales.transform(lambda s:s.shift(1).rolling(w,min_periods=1).mean());f1.append(c)
        if w==7:
            d['sales_std7']=g.sales.transform(lambda s:s.shift(1).rolling(7,min_periods=1).std(ddof=0));f1.append('sales_std7')
    d['sales_same_weekday4']=pd.concat([g.sales.shift(k) for k in (7,14,21,28)],axis=1).mean(axis=1)
    d['sales_ewm']=g.sales.transform(lambda s:s.shift(1).ewm(alpha=.3,adjust=False).mean())
    f1+=['sales_same_weekday4','sales_ewm','weekday','is_weekend']+CATS
    d['stockout_hours_lag1']=g.stockout_hours.shift(1)
    f2=['stockout_hours_lag1']
    if 'stockout_start' in d:
        d['stockout_start_lag1']=g.stockout_start.shift(1);f2+=['stockout_start_lag1']
    d['stockout_hours_mean7']=g.stockout_hours.transform(lambda s:s.shift(1).rolling(7,min_periods=1).mean())
    d['stockout_hours_ewm']=g.stockout_hours.transform(lambda s:s.shift(1).ewm(alpha=.3,adjust=False).mean())
    d['_stockout_day']=(d.stockout_hours>0).astype(int)
    for w in (7,14):d[f'stockout_days{w}']=d.groupby(KEY)._stockout_day.transform(lambda s:s.shift(1).rolling(w,min_periods=1).sum())
    f2+=['stockout_hours_mean7','stockout_hours_ewm','stockout_days7','stockout_days14']
    d=d[d.dt>=pd.Timestamp('2024-04-11')].copy()
    return d,{'F1':f1,'F2':f1+f2}

def read_raw_parquet(path,pairs):
    # Optional exact hourly pilot. Batch reading avoids expanding 4.5M arrays at once.
    import pyarrow.parquet as pq
    cols=KEY+['city_id','dt','sale_amount','stock_hour6_22_cnt','hours_sale','hours_stock_status']+CATS
    chunks=[]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=65536,columns=cols):
        x=sample_filter(batch.to_pandas(),pairs)
        if x.empty:continue
        hs=np.stack(x.pop('hours_sale'));st=np.stack(x.pop('hours_stock_status'))
        assert hs.shape[1]==st.shape[1]==24 and np.isin(st,[0,1]).all()
        w=st[:,6:22]; x['sales']=hs.sum(1);x['sales_window']=hs[:,6:22].sum(1)
        x['stockout_hours']=w.sum(1);x['stockout_start']=np.where(w.any(1),w.argmax(1)+6,22)
        assert (x.stockout_hours==x.stock_hour6_22_cnt).all(), 'Stockout count mismatch'
        chunks.append(x)
    d=pd.concat(chunks,ignore_index=True)
    print('Hourly sum vs sale_amount max absolute difference:',(d.sales-d.sale_amount).abs().max())
    print('Sales outside 06–22 share:',1-d.sales_window.sum()/d.sales.sum())
    return d

def load_final(folder,pairs):
    f=json.loads((folder/'feature_sets.json').read_text()); fs={k:f[k] for k in ('F1','F2','F3')}
    assert [len(fs[k]) for k in fs]==[17,23,37], 'Feature contract changed; review with M2'
    assert set(fs['F1'])<set(fs['F2'])<set(fs['F3'])
    forbid=set(ID+['demand','sales','stockout_hours','offshelf']+f.get('context',[]))
    assert all(len(v)==len(set(v)) and not set(v)&forbid for v in fs.values())
    cols=list(dict.fromkeys(ID+['city_id','sales','demand','stockout_hours','offshelf']+fs['F3']))
    import pyarrow.parquet as pq
    blocks=[]
    for split,days in [('train',76),('eval',7)]:
        chunks=[]
        for b in pq.ParquetFile(folder/f'features_{split}.parquet').iter_batches(batch_size=65536,columns=cols):
            x=sample_filter(b.to_pandas(),pairs)
            if len(x):chunks.append(x)
        x=pd.concat(chunks,ignore_index=True);x['dt']=pd.to_datetime(x.dt);check_panel(x,days)
        assert len(x.groupby(KEY))==len(pairs)
        assert (x.demand+1e-5>=x.sales).all();assert np.allclose(x.loc[x.stockout_hours==0,'sales'],x.loc[x.stockout_hours==0,'demand'],atol=1e-5)
        blocks.append(x)
    return pd.concat(blocks,ignore_index=True).sort_values(ID),fs

def period(d,name,start=None):
    a,b=BOUNDARIES[name]
    if start and name=='train':a=max(a,start)
    return d.loc[d.dt.between(a,b)].copy()

def eligible(d):return d.stockout_hours.eq(0)

def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p);e=p-y;den=y.sum()
    return {'MAE':np.abs(e).mean(),'RMSE':np.sqrt(np.mean(e**2)), 'WAPE_pct':100*np.abs(e).sum()/den if den else np.nan,'Bias_pct':100*e.sum()/den if den else np.nan,'n':len(y)}

GRIDS={'Ridge':[{'alpha':.1},{'alpha':1.},{'alpha':10.}], 'kNN':[{'n_neighbors':k} for k in (10,25,50)], 'RF':[{'max_depth':d} for d in (8,12,18)], 'LightGBM':[{'num_leaves':k} for k in (15,31,63)]}

def model_factory(name,features,params):
    cats=[c for c in features if c in CATS];num=[c for c in features if c not in cats]
    pre=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler() if name in ('Ridge','kNN') else 'passthrough')]),num),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats)])
    base={'Ridge':lambda:Ridge(**params),'kNN':lambda:KNeighborsRegressor(weights='distance',n_jobs=2,**params),'RF':lambda:RandomForestRegressor(n_estimators=80,min_samples_leaf=10,n_jobs=2,random_state=SEED,**params),'LightGBM':lambda:LGBMRegressor(n_estimators=180,learning_rate=.05,min_child_samples=30,verbosity=-1,random_state=SEED,n_jobs=2,**params)}[name]()
    return Pipeline([('pre',pre),('model',base)])

def predict(m,x,features):return np.maximum(m.predict(x[features]),0)

def tune(train,name,features):
    folds=[('2024-05-21','2024-05-22','2024-05-28'),('2024-05-28','2024-05-29','2024-06-04')]
    records=[]
    for params in GRIDS[name]:
        errors=[]
        for end,a,b in folds:
            tr=train[(train.dt<=end)&eligible(train)];va=train[train.dt.between(a,b)&eligible(train)]
            assert len(tr) and len(va)
            m=model_factory(name,features,params).fit(tr[features],tr.sales);p=predict(m,va,features)
            errors.append(np.abs(va.sales.to_numpy()-p))
        records.append((np.concatenate(errors).mean(),params))
    return min(records,key=lambda a:a[0])[1],records

def run(d,fs,out,final=False,train_start=None,tuning=True):
    out.mkdir(parents=True,exist_ok=True)
    train=period(d,'train',train_start); sel=period(d,'selection');cal=period(d,'calibration')
    tr=train[eligible(train)]; se=sel[eligible(sel)]
    assert len(tr)>0 and len(se)>0
    print('Eligible rows:',len(tr),len(se),int(eligible(cal).sum()),flush=True)
    rows=[];preds={};tuned={};cv=[]
    for name,col in [('Naive','sales_lag1'),('Seasonal Naive','sales_lag7'),('Moving Average','sales_mean7')]:
        p=sel[col].to_numpy();rows.append({'model':name,'features':'F1','seconds':0,**metrics(se.sales,p[eligible(sel)])});preds[(name,'F1')]=(None,col)
    richest='F3' if final else 'F2'
    for name in GRIDS:
        # F1 parameter search for ablation models; richest features for standalone benchmark models.
        base='F1'  # tune on raw history to avoid F3-contaminated internal validation
        params,rec=tune(train,name,fs[base]) if tuning else (GRIDS[name][1],[])
        tuned[name]=params
        for score,par in rec:cv.append({'model':name,'features':base,'params':json.dumps(par),'cv_MAE':score})
        sets=list(fs) if name in ('Ridge','RF') else [richest]
        for f in sets:
            start=time.perf_counter();m=model_factory(name,fs[f],params).fit(tr[fs[f]],tr.sales);p=predict(m,sel,fs[f]);sec=time.perf_counter()-start
            row={'model':name,'features':f,'seconds':sec,**metrics(se.sales,p[eligible(sel)])};rows.append(row);preds[(name,f)]=(m,None);print(name,f,round(row['MAE'],5),flush=True)
    results=pd.DataFrame(rows).sort_values('MAE');results.to_csv(out/'selection_metrics.csv',index=False)
    pd.DataFrame(cv,columns=['model','features','params','cv_MAE']).to_csv(out/'cv_results.csv',index=False);(out/'chosen_parameters.json').write_text(json.dumps(tuned,indent=2))
    # Select on selection only, including simple baselines as legitimate candidates.
    best=results.iloc[0];key=(best.model,best.features);print('Selected:',key,flush=True)
    def emit(block,name):
        output=[]
        for (model,f),(m,col) in preds.items():
            p=block[col].to_numpy() if m is None else predict(m,block,fs[f]);x=block[ID+['sales','stockout_hours']+(['city_id','demand','offshelf'] if final else [])].copy()
            x['split']=name;x['model']=model;x['feature_set']=f;x['seed']=SEED;x['eligible']=eligible(block).to_numpy();x['y']=x.sales;x['pred']=p;x['residual']=np.where(x.eligible,x.sales-x.pred,np.nan);output.append(x)
        return pd.concat(output,ignore_index=True)
    emit(sel,'selection').to_csv(out/'selection_predictions.csv',index=False)
    cp=emit(cal,'calibration');cp.to_csv(out/'calibration_predictions.csv',index=False)
    cp[(cp.model==key[0])&(cp.feature_set==key[1])].to_csv(out/'selected_calibration_predictions.csv',index=False)
    (out/'selected_model.json').write_text(json.dumps({'model':key[0],'feature_set':key[1],'selection_MAE':float(best.MAE),'tuned':tuning,'pilot':not final},indent=2))
    # No final test in pilot. In final mode, evaluate once after selection is frozen.
    if final:
        # Fix secondary label models before looking at the holdout.
        label_models={target:model_factory('RF',fs['F3'],tuned['RF']).fit(train[fs['F3']],train[target]) for target in ('sales','demand')}
        test=period(d,'test');tp=emit(test,'test');tp.to_csv(out/'test_predictions.csv',index=False)
        tp[(tp.model==key[0])&(tp.feature_set==key[1])].to_csv(out/'selected_test_predictions.csv',index=False)
        tt=[]
        for (m,f),x in tp.groupby(['model','feature_set']):
            z=x[x.eligible];c=x[~x.eligible];tt.append({'model':m,'features':f,**metrics(z.sales,z.pred),'censored_n':len(c),'below_observed_sales_pct':100*(c.pred<c.sales).mean() if len(c) else np.nan})
        pd.DataFrame(tt).to_csv(out/'test_metrics.csv',index=False)
        # Paired store bootstrap on RF F1 versus F3: common observed evaluation labels only.
        a=tp[(tp.model=='RF')&(tp.feature_set=='F1')&tp.eligible][ID+['sales','pred']]
        b=tp[(tp.model=='RF')&(tp.feature_set=='F3')&tp.eligible][ID+['pred']]
        z=a.merge(b,on=ID,validate='one_to_one',suffixes=('_f1','_f3'))
        assert len(z)==len(a)==len(b)
        z['delta']=abs(z.sales-z.pred_f1)-abs(z.sales-z.pred_f3)
        g=z.groupby('store_id').delta.agg(['sum','size']).to_numpy();rng=np.random.default_rng(SEED)
        ix=rng.integers(0,len(g),size=(2000,len(g)));boot=g[ix,0].sum(1)/g[ix,1].sum(1)
        pd.DataFrame([{'comparison':'RF F1 minus F3','MAE_difference':z.delta.mean(),'CI_low':np.quantile(boot,.025),'CI_high':np.quantile(boot,.975),'stores':len(g),'n':len(z)}]).to_csv(out/'H1_paired_bootstrap.csv',index=False)
        # Same full training rows, same RF and features, different training labels.
        rr=[]; pp=[]
        for target,model in label_models.items():
            for split,block in [('selection',sel),('calibration',cal),('test',test)]:
                pr=predict(model,block,fs['F3']); mask=eligible(block); cens=~mask
                rr.append({'split':split,'training_target':target,**metrics(block.loc[mask,'sales'],pr[mask]),
                           'censored_n':int(cens.sum()),'below_observed_sales_pct':100*(pr[cens]<block.loc[cens,'sales']).mean(),
                           'mean_observed_shortfall':np.maximum(block.loc[cens,'sales'].to_numpy()-pr[cens],0).mean()})
                z=block[ID+['city_id','sales','demand','stockout_hours','offshelf']].copy()
                z['split']=split;z['model']='RF';z['feature_set']='F3';z['training_target']=target
                z['eligible']=mask;z['pred']=pr;z['y']=z.sales;z['residual']=np.where(mask,z.sales-z.pred,np.nan)
                pp.append(z)
        pd.DataFrame(rr).to_csv(out/'target_comparison.csv',index=False)
        pd.concat(pp,ignore_index=True).to_csv(out/'target_predictions.csv',index=False)
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['pilot','hourly','final'],default='pilot');p.add_argument('--raw',type=Path,default=Path('cleaned_data.parquet'));p.add_argument('--member2',type=Path,default=Path('member2_output'));p.add_argument('--allow-exploratory-final',action='store_true');p.add_argument('--asof-correction-confirmed',action='store_true');p.add_argument('--quick',action='store_true');a=p.parse_args()
    pairs=pd.read_csv('sample_series.csv')
    if a.mode=='final':
        if not (a.asof_correction_confirmed or a.allow_exploratory_final):p.error('Confirm time-safe M2 correction or explicitly allow exploratory final. Original M2 exports are not safe for internal temporal validation.')
        d,fs=load_final(a.member2,pairs);run(d,fs,Path('outputs_final' if a.asof_correction_confirmed else 'outputs_exploratory'),True,'2024-04-25' if a.asof_correction_confirmed else None,not a.quick)
    else:
        raw=pd.read_csv('pilot_scalar_sample.csv') if a.mode=='pilot' else read_raw_parquet(a.raw,pairs)
        d,fs=make_pilot(raw);run(d,fs,Path('outputs_pilot' if a.mode=='pilot' else 'outputs_hourly_pilot'),tuning=not a.quick)
if __name__=='__main__':main()
