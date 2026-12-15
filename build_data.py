import pandas as pd, numpy as np, json, re
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import *
df=pd.read_csv('cleaned_batting_stats.csv')
df = df[(df.duplicated(['Player','Year'],keep=False)==False) | (df['Team'].str.contains('TM'))]
n_dedup=len(df)
df=df[df['Year']!=2020].drop(['Rk','RowNum'],axis=1)
df['Awards']=df['Awards'].fillna('')
df['AllStar']=df['Awards'].str.contains('AS').astype(int)
df['SilverSlugger']=df['Awards'].str.contains('SS').astype(int)
for a,b in [('HR_pct','HR'),('BB_pct','BB'),('K_pct','SO'),('SB_pct','SB')]: df[a]=df[b]/df['PA']*100
F=['PA','Age','OPS+','HR_pct','BB_pct','K_pct','SB_pct']
X=df[F]
def fixname(s):
    try: s=s.encode('latin1').decode('utf8')
    except Exception: pass
    return re.sub(r'[#*?]','',s).strip()
out={'n_raw':4502,'n_dedup':n_dedup,'n':len(df),'features':F,'medians':X.median().round(3).to_dict(),'std':X.std().round(4).to_dict(),
     'mins':X.quantile(.01).to_dict(),'maxs':X.quantile(.99).to_dict()}
def tree_json(t,feat,Xa,ya):
    tr=t.tree_
    P=t.decision_path(Xa).toarray().astype(bool); yv=ya.values
    def node(i):
        m=P[:,i]
        d={'n':int(m.sum()),'w':int(yv[m].sum())}
        if tr.children_left[i]!=-1:
            d.update(f=feat[tr.feature[i]],t=round(float(tr.threshold[i]),2),l=node(tr.children_left[i]),r=node(tr.children_right[i]))
        return d
    return node(0)
models={}
for key,target in [('as','AllStar'),('ss','SilverSlugger')]:
    y=df[target]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.33,random_state=100,stratify=y)
    dt0=DecisionTreeClassifier(criterion='entropy',random_state=100).fit(Xtr,ytr)
    lr0=LogisticRegression(max_iter=1000).fit(Xtr,ytr)
    dt=DecisionTreeClassifier(criterion='entropy',max_depth=4,class_weight='balanced',random_state=100).fit(Xtr,ytr)
    lr=LogisticRegression(class_weight='balanced',max_iter=1000).fit(Xtr,ytr)
    def mets(m):
        p=m.predict(Xte); tn,fp,fn,tp=confusion_matrix(yte,p).ravel()
        return dict(acc=accuracy_score(yte,p),prec=precision_score(yte,p),rec=tp/(tp+fn),spec=tn/(tn+fp),f1=f1_score(yte,p),cm=[int(tn),int(fp),int(fn),int(tp)])
    prob=lr.predict_proba(Xte)[:,1]
    fpr,tpr,_=roc_curve(yte,prob)
    idx=np.unique(np.linspace(0,len(fpr)-1,120).astype(int))
    # prior correction for balanced weights
    n1,n0=ytr.sum(),len(ytr)-ytr.sum()
    shift=np.log(n0/n1)
    pc=1/(1+np.exp(-(np.log(prob/(1-prob))-shift)))
    # calibration check by decile
    cal=pd.DataFrame({'p':pc,'y':yte.values}); cal['b']=pd.qcut(cal.p,10,duplicates='drop')
    calt=cal.groupby('b',observed=True).agg(pred=('p','mean'),act=('y','mean')).round(3).values.tolist()
    models[key]=dict(target=target,rate=float(y.mean()),winners=int(y.sum()),
      dt_raw=mets(dt0),lr_raw=mets(lr0),dt=mets(dt),lr=mets(lr),
      auc_labels=roc_auc_score(yte,lr.predict(Xte)),auc_prob=roc_auc_score(yte,prob),
      roc=[[round(fpr[i],4),round(tpr[i],4)] for i in idx],
      coef=dict(zip(F,lr.coef_[0].tolist())),intercept=float(lr.intercept_[0]),shift=float(shift),
      odds=dict(zip(F,np.exp(lr.coef_[0]*X.std().values).tolist())),
      imp=dict(zip(F,dt.feature_importances_.tolist())),tree=tree_json(dt,F,X,y),cal=calt)
    print(key,models[key]['dt'],models[key]['lr'],'aucL',models[key]['auc_labels'],'aucP',models[key]['auc_prob'])
    print(' odds',models[key]['odds']); print(' cal',calt)
out['models']=models
# scatter points
d=df.copy(); d['name']=d['Player'].map(fixname)
pts=d[['name','Year','Team','PA','Age','OPS+','HR_pct','BB_pct','K_pct','SB_pct','HR','AllStar','SilverSlugger','WAR']]
out['pts']=[[r[0],int(r[1]),r[2],int(r[3]),int(r[4]),int(r[5]),round(r[6],2),round(r[7],2),round(r[8],2),round(r[9],2),int(r[10]),int(r[11]),int(r[12]),r[13]] for r in pts.itertuples(index=False,name=None)]
# OPS+ bins share
b=pd.cut(df['OPS+'],[-50,60,80,100,120,140,160,250])
out['opsbins']=df.groupby(b,observed=True).agg(n=('AllStar','size'),as_=('AllStar','mean'),ss=('SilverSlugger','mean')).reset_index().assign(bin=lambda t:t['OPS+'].astype(str)).drop(columns='OPS+').values.tolist()
print(out['opsbins'])
json.dump(out,open('data.json','w'),separators=(',',':'),default=float)
import os;print(os.path.getsize('data.json'))

# ---- Exploratory data analysis (matches HeatMapEDA.ipynb) ----
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
cols=F+['AllStar','SilverSlugger']
cm=df[cols].corr()
yr=df.groupby('Year')[['PA','HR','BB','SO','SB']].sum()
by=df.groupby(['Year','AllStar'])[['OPS+','PA','HR_pct']].mean().unstack('AllStar')
Xv=add_constant(df[F])
out['eda']={'cols':cols,'corr':cm.round(3).values.tolist(),
 'years':[int(y) for y in yr.index],
 'rates':{k:(yr[c]/yr['PA']*100).round(3).tolist() for k,c in [('HR_pct','HR'),('BB_pct','BB'),('K_pct','SO'),('SB_pct','SB')]},
 'asOps':by[('OPS+',1)].round(1).tolist(),'otOps':by[('OPS+',0)].round(1).tolist(),
 'vif':{f:round(variance_inflation_factor(Xv.values,i+1),2) for i,f in enumerate(F)}}
json.dump(out,open('data.json','w'),separators=(',',':'),default=float)
print('eda added')

# ---- Hits & misses: corrected All-Star chance + award strings per season ----
m=out['models']['as']
z=m['intercept']+sum(m['coef'][f]*d[f] for f in F)
pc=1/(1+np.exp(-(z-m['shift'])))
for p,v,a in zip(out['pts'],pc.values,d['Awards'].values):
    p.append(round(float(v),4)); p.append(a)
toks=[t.split('-')[0] for a in df['Awards'] for t in a.split(',') if t]
import collections
out['awardCounts']={k:sum(1 for a in df['Awards'] if any(t.split('-')[0]==k for t in a.split(','))) for k in ['AS','SS','MVP','GG','ROY']}
json.dump(out,open('data.json','w'),separators=(',',':'),default=float)
print(out['awardCounts'])
