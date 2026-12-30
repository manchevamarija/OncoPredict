"""Build from the three trusted original research archives, using the first outer split."""
from pathlib import Path
import numpy as np, pandas as pd, json,zipfile,tarfile,io,sys,ast,tempfile,threadpoolctl
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads'
z=zipfile.ZipFile(root/'OncoPredict_STEP0_STEP1_archive.zip')
za=zipfile.ZipFile(root/'step2a_package.zip')
def csv(z,key):return pd.read_csv(io.BytesIO(z.read(key)))
with tarfile.open(root/'oncopredict_step0_inputs.tar') as tf:
 blob=tf.extractfile('trace/data/TCGA-KIRC/titan/20x/part-00000.parquet').read()
with tempfile.TemporaryDirectory() as tmp,threadpoolctl.threadpool_limits(limits=1):
 pkg=Path(tmp)/'op';pkg.mkdir()
 for n in ['__init__','pipeline','preprocess','coxridge','cohort','metrics','step2a','controls']:
  (pkg/(n+'.py')).write_bytes(za.read('oncopredict/'+n+'.py'))
 sys.path.insert(0,tmp)
 from op import pipeline as pl,cohort,step2a as s
 cfg=json.loads(z.read('config_step1.json'))
 df,X=cohort.load_cohort(io.BytesIO(z.read('step0_final_tables/21_kirc_cohort_manifest.csv')),io.BytesIO(blob))
 f=csv(z,'step1_outputs/e1/e1_per_fold.csv').iloc[0]
 p=csv(z,'step1_outputs/e1/e1_fold_assignments.csv')
 te=df.index.isin(p[(p['repeat']==0)&(p.fold==0)].patient)
 tr=~te
 assert len(df)==489 and te.sum()==163 and f['repeat']==f.fold==0
 T=df['PFI.time'].to_numpy(float);D=df.PFI.to_numpy(int)
 grid=np.array(cfg['time_grid']);train=df.iloc[tr];test=df.iloc[te]
 days=np.unique(np.r_[0,365,730,1095,T[tr&(D==1)&(T<=1095)]])
 km=[ [0,1.] ];sur=1.
 for t in sorted(set(T[(T<=1095)&(D==1)])):
  sur*=1-((T==t)&(D==1)).sum()/(T>=t).sum();km.append([t,sur])
 km.append([1095,sur])
 out=dict(days=days,km=km,stages=s.STAGES,grades=s.GRADES,models=[],imp=[],examples=[])
 fits=[];imps=[]
 for name in ['M1','M3']:
  fit=pl.fit_model(name,train,X[tr],T[tr],D[tr],ast.literal_eval(f['params_'+name]),cfg)
  pre,c=fit;fits.append(fit)
  vals,_=pl.predict_surv(*fit,test,X[te],grid)
  ibs=pl.ibs(vals,T[te],D[te],grid,pl.KMCensoring(T[tr],D[tr]))
  assert abs(ibs-f['IBS_'+name])<2e-7
  print(name,ibs,c.coef_[:6])
  if name=='M1':
   from scipy.stats import spearmanr
   design=pre.transform(train,X[tr])[0];eta=design@c.coef_;ts=T[tr];ds=D[tr]
   resid=[];time=[]
   for idx in np.flatnonzero(ds==1):
    keep=ts>=ts[idx]
    resid.append(design[idx]-np.average(design[keep],axis=0,weights=np.exp(eta[keep])))
    time.append(ts[idx])
   trend=[np.corrcoef(np.log(time),col)[0,1] for col in np.array(resid).T]
   print('PH',len(time),trend[:7])
   pd.DataFrame({'term':['age','sex','II','III','IV','G3','G4'],'r_log_time':trend[:7],'spearman':[spearmanr(time,col).statistic for col in np.array(resid).T[:7]]}).to_csv('ph.csv',index=False)

  out['models'].append(dict(beta=c.coef_,H=c.baseline_cumhaz(days)))
 for kind in ['clinical','titan']:
  imp=s.Imputer(kind).fit(train,X[tr]);imps.append(imp);models=[]
  for (sc,m,_),levels in zip([imp.I1,imp.I2,imp.I3],[s.STAGES,s.GRADES,s.STAGES]):
   weight=m.coef_/sc.scale_;inter=m.intercept_-weight@sc.mean_
   models.append([np.r_[inter[list(m.classes_).index(l)],weight[list(m.classes_).index(l)]] for l in levels])
  out['imp'].append(models)
 out.update(mu=pre.age_mu_,sd=pre.age_sd_,lo=int(train.age.min()),hi=int(train.age.max()))
 from sklearn.neural_network import MLPClassifier
 from sklearn.preprocessing import StandardScaler
 imp=imps[1]
 scaler=StandardScaler().fit(imp._base(train,X[tr]))
 def labels(data):
  return np.array([s.STAGES.index(st)*3+s.GRADES.index(gr) for st,gr in zip(data.stage_group,data.grade_model)])
 neural=MLPClassifier(hidden_layer_sizes=(16,),activation='relu',random_state=2026,solver='adam',max_iter=1500,alpha=1.,learning_rate_init=.003,tol=.0001,n_iter_no_change=10)
 # Choose epoch by inner validation only. Refit from scratch on all 326 training rows.
 from sklearn.base import clone
 from sklearn.metrics import log_loss
 idx=np.random.default_rng(2026).permutation(len(train));val,inner=idx[:65],idx[65:]
 prep=s.Imputer('titan').fit(train.iloc[inner],X[tr][inner])
 Z=prep._base(train,X[tr]);Z=StandardScaler().fit(Z[inner]).transform(Z)
 probe=clone(neural);L=[];yt=labels(train)
 for epoch in range(300):
  probe.partial_fit(Z[inner],yt[inner],classes=np.arange(12))
  L.append(log_loss(yt[val],probe.predict_proba(Z[val]),labels=np.arange(12)))
 epochs=int(np.argmin(L))+1
 print('inner-selected epochs',epochs)
 Z=scaler.transform(imp._base(train,X[tr]))
 for epoch in range(epochs):neural.partial_fit(Z,yt,classes=np.arange(12))
 def score(P):
  y=labels(test);return [float(-np.log(np.maximum(1e-15,P[np.arange(len(y)),y])).mean()),float(np.mean(P.argmax(1)==y))]
 pred=np.zeros((163,12));pred[:,neural.classes_]=neural.predict_proba(scaler.transform(imp._base(test,X[te])))
 scores=[score(s.combo_probs(i,s.masked_table(test,'SG'),X[te],'SG')) for i in imps]+[score(pred)]
 print('loss acc',scores,neural.n_iter_,neural.classes_)
 out['nn']=dict(mu=scaler.mean_,sd=scaler.scale_,weights=neural.coefs_,bias=neural.intercepts_,classes=neural.classes_,scores=scores)
 assert pre.k==8 and np.allclose(pre.pca_.components_,imp.img_.pca_.components_)
 def projection(pr):
  return dict(mu=pr.emb_mu_,sd=pr.emb_sd_,W=pr.pca_.components_,center=pr.pca_.mean_)
 other=test.iloc[[0]].assign(tss_code='UNSEEN_CENTER')
 out['external']=dict(proj=projection(pre),cox=[m.transform(other,X[te][:1])[0][0,7:14] for m,c in fits],imp=[i._base(other,X[te][:1])[0,2:9] for i in imps])
 assert pre.tss_has_other_ and imp.tss_.tss_has_other_
 assert np.allclose(pre.transform(test,X[te])[0][:,-8:],imp._base(test,X[te])[:,-8:])
 Path('nn_ref.json').write_text(json.dumps(pred.tolist()))
 np.save('test_input.npy',X[te][0].astype('float32'))
 np.savez('test_batch.npz',X=X[te],age=test.age.to_numpy(float),sex=(test.sex=='MALE').to_numpy(int),y=labels(test))

 refs=[]
 for j in range(163):
  df0=test.iloc[[j]].copy();emb=X[te][j:j+1]
  out['examples'].append(dict(cox=[m.transform(df0,emb)[0][0,7:] for m,c in fits],imp=[i._base(df0,emb)[0,2:] for i in imps]))
  if j>=3:continue
  for age,sex,st,gr in [(60,'FEMALE',1,1),(48,'MALE',0,0),(70,'FEMALE',3,2),(54,'MALE',2,1)]:
   row=df0.assign(age=age,sex=sex,stage_group=s.STAGES[st],grade_model=s.GRADES[gr])
   for pat in ['','SG','S','G']:
    if pat:
     t=s.masked_table(row,pat);cells=s.combo_predict(*fits[0],t,emb,days)
     curves=[s.mix(s.combo_probs(i,t,emb,pat),*cells)[0][0] for i in imps]
    else:curves=[pl.predict_surv(*fit,row,emb,days)[0][0] for fit in fits]
    refs.append([[j,age,int(sex=='MALE'),-1 if 'S' in pat else st,-1 if 'G' in pat else gr],curves])
 print(out['stages'],out['grades'],out['mu'],out['sd'],out['lo'],out['hi'],km[-1])
 m=csv(za,'step2a_outputs/per_fold_x5.csv')
 out['experiments']={}
 for (mech,pat,rate),g in m[m.replicate==0].groupby(['mechanism','pattern','p']):
  assert len(g)==15
  out['experiments'][f'{mech}-{pat}-{round(rate*100)}']=g[['IBS_A','IBS_B']].values
 print(len(out['experiments']))
 for k in ['imputer_diagnostics','mask_variability','mask_variability_per_replicate']:
  Path(k+'.csv').write_bytes(za.read('step2a_outputs/'+k+'.csv'))
 def save(n,a):Path(n+'.json').write_text(json.dumps(a,default=lambda v:v.tolist(),allow_nan=False),encoding='utf8')
 save('v4model',out);save('v4reference',refs)


