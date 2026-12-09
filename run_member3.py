"""Run exploratory M3 experiments with Member 2 exports (or cached 500-series CSVs).
The supplied M2 correction uses the full official training period, so F3 and corrected-target results are retrospective, not leakage-free temporal validation.
"""
from pathlib import Path
import json, argparse
import numpy as np
import pandas as pd
from modeling import check_panel, run, load_final, KEY, ID, period
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--member2',type=Path,default=Path('.'))
    ap.add_argument('--cached',action='store_true',help='Use the supplied exact sampled CSVs rather than Parquet.')
    ap.add_argument('--quick',action='store_true')
    args=ap.parse_args()
    pairs=pd.read_csv('sample_series.csv')
    if args.cached:
        d=pd.concat([pd.read_csv('sample_train.csv',parse_dates=['dt']),pd.read_csv('sample_eval.csv',parse_dates=['dt'])],ignore_index=True)
        fs0=json.loads(Path('feature_sets.json').read_text());fs={k:fs0[k] for k in ['F1','F2','F3']}
    else:
        d,fs=load_final(args.member2,pairs)
    assert [len(fs[k]) for k in ['F1','F2','F3']]==[17,23,37]
    assert set(fs['F1'])<set(fs['F2'])<set(fs['F3'])
    assert not d.duplicated(ID).any()
    check_panel(d,83)
    assert len(d.groupby(KEY))==len(pairs)==500
    assert (d.demand+1e-5>=d.sales).all()
    assert np.allclose(d.loc[d.stockout_hours==0,'demand'],d.loc[d.stockout_hours==0,'sales'])
    assert np.isfinite(d[list(fs['F3'])+['sales','demand']].to_numpy()).all()
    o=Path('outputs_exploratory');o.mkdir(exist_ok=True)
    rows=[]
    for name in ['train','selection','calibration','test']:
        q=period(d,name)
        rows.append({'split':name,'first_date':str(q.dt.min().date()),'last_date':str(q.dt.max().date()),'rows':len(q),'eligible':int(q.stockout_hours.eq(0).sum()),'censored':int(q.stockout_hours.gt(0).sum()),'offshelf':int(q.offshelf.sum())})
    pd.DataFrame(rows).to_csv(o/'split_audit.csv',index=False)
    run(d.sort_values(ID),fs,o,final=True,tuning=not args.quick)
if __name__=='__main__':main()
