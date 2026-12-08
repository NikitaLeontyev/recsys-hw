import numpy as np
import pandas as pd
from collections import defaultdict
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, roc_auc_score
from .i2i import FEATURES

def fit_boost(X,y,device='auto',seed=42,iterations=300):
    if len(np.unique(y))!=2:
        raise ValueError('Для обучения нужны оба класса. Увеличьте выборку.')
    kw=dict(iterations=iterations,depth=6,learning_rate=.08,random_seed=seed,
            verbose=False,allow_writing_files=False,thread_count=6)
    if device not in ('auto','GPU','CPU'):
        raise ValueError('device должен быть auto, GPU или CPU')
    if device in ('auto','GPU'):
        try:
            from catboost.utils import get_gpu_device_count
            if get_gpu_device_count()>0:
                m=CatBoostClassifier(**kw,task_type='GPU',devices='0')
                m.fit(X,y)
                return m,'GPU'
        except Exception as e:
            print('GPU недоступен, переход на CPU:',str(e)[:250])
    m=CatBoostClassifier(**kw,task_type='CPU')
    m.fit(X,y)
    return m,'CPU'

def relevance(pairs,seed=42,device='auto'):
    df=pairs.copy()
    anchors=np.unique(df.a)
    rng=np.random.default_rng(seed);rng.shuffle(anchors)
    n=len(anchors)
    train=anchors[:int(.7*n)]; valid=anchors[int(.7*n):int(.85*n)]; test=anchors[int(.85*n):]
    mask=df.a.isin(train)
    m,used=fit_boost(df.loc[mask,FEATURES],df.loc[mask,'relevant'],device,seed,220)
    df['relevance_score']=m.predict_proba(df[FEATURES])[:,1]
    val=df[df.a.isin(valid)]
    if val.relevant.nunique()<2:
        raise ValueError('Слишком мало классов в валидации релевантности.')
    thresholds=np.arange(.20,.86,.05)
    # F1 выбирается только по validation; test anchors используются для отчета.
    threshold=float(max(thresholds,key=lambda t:f1_score(val.relevant,val.relevance_score>=t,zero_division=0)))
    df['keep']=df.relevance_score>=threshold
    held=df[df.a.isin(test)]
    n_anchor=len(test)
    report=pd.DataFrame([
        {'stage':'До фильтра','related_fraction':held.relevant.mean(),'mean_list_length':len(held)/n_anchor,'pairs':len(held)},
        {'stage':'После фильтра','related_fraction':held.loc[held.keep,'relevant'].mean(),
         'mean_list_length':held.keep.sum()/n_anchor,'pairs':int(held.keep.sum())}])
    print('Релевантность:',used,'; порог:',round(threshold,2),
          '; F1 held-out:',round(f1_score(held.relevant,held.keep,zero_division=0),4))
    if held.relevant.nunique()==2:
        print('ROC-AUC held-out:',round(roc_auc_score(held.relevant,held.relevance_score),4))
    return df,report,threshold

def build_lists(df,filtered=False):
    out={}
    d=df[df.keep] if filtered else df
    for a,g in d.groupby('a',sort=False):
        out[int(a)]=(g.b.to_numpy(dtype=np.int32),g.index.to_numpy(dtype=np.int64),
                     g.relevance_score.to_numpy(dtype=np.float32))
    return out

def user_anchors(u,ix):
    return [ix[i] for i,r in u['history'].items() if r==1 and i in ix]

def observed_pairs(users,ix,lists,split,max_anchors=40,seed=42):
    rng=np.random.default_rng(seed)
    rows=[]
    for uid,u in users.items():
        targets={ix[i]:r for i,r in u[split].items() if i in ix and r in (0,1)}
        if not targets: continue
        anchors=user_anchors(u,ix)
        if len(anchors)>max_anchors:
            anchors=rng.choice(anchors,max_anchors,replace=False)
        for a in anchors:
            if a not in lists: continue
            bs,idx,_=lists[a]
            rows.extend((uid,int(a),int(j),int(targets[int(b)])) for b,j in zip(bs,idx) if int(b) in targets)
    return pd.DataFrame(rows,columns=['uid','a','pair_id','label'])

ATTR_FEATURES=FEATURES+['relevance_score']

def attraction(df,examples,device='auto',seed=42):
    if examples.empty: raise ValueError('Нет пар для аттрактивности. Увеличьте выборку.')
    features=df.loc[examples.pair_id,ATTR_FEATURES].reset_index(drop=True)
    m,used=fit_boost(features,examples.label,device,seed,300)
    df=df.copy()
    df['attraction_score']=m.predict_proba(df[ATTR_FEATURES])[:,1]
    print('Аттрактивность:',used,'; обучающих наблюдений:',len(examples),
          '; доля положительных:',round(examples.label.mean(),4))
    return df

def ndcg(labels,total,k=10):
    labels=np.asarray(labels,dtype=float)[:k]
    dcg=np.sum(labels/np.log2(np.arange(2,len(labels)+2)))
    ideal=np.sum(1/np.log2(np.arange(2,min(k,total)+2)))
    return float(dcg/ideal) if ideal else 0.

def group_eval(df,examples):
    if examples.empty: raise ValueError('Нет валидационных пар.')
    x=examples.join(df[['relevance_score','attraction_score']],on='pair_id')
    res=[]
    for _,g in x.groupby(['uid','a'],sort=False):
        total=int(g.label.sum())
        if not total or g.label.nunique()<2: continue
        res.append([ndcg(g.sort_values(c,ascending=False,kind='stable').label,total)
                    for c in ('relevance_score','attraction_score')])
    if not res: raise ValueError('Нет групп с обеими оценками. Увеличьте выборку.')
    return pd.DataFrame({'ranking':['Релевантность','Аттрактивность'],
                         'NDCG@10':np.mean(res,axis=0),'groups':len(res)})

def pool(u,ix,lists,df,split,score='relevance_score'):
    # На тесте исключаем все известные train-взаимодействия.
    known=set(u['train']) if split=='test' else set(u['history'])|set(u['attraction'])
    seen={ix[i] for i in known if i in ix}
    best={}
    for a in user_anchors(u,ix):
        if a not in lists: continue
        bs,idx,rels=lists[a]
        scores=rels if score=='relevance_score' else df[score].to_numpy()[idx]
        for b,s in zip(bs,scores):
            b=int(b)
            if b not in seen and (b not in best or s>best[b]):
                best[b]=float(s)
    return sorted(best,key=lambda b:(-best[b],b))

def evaluation_users(users,ix,split):
    cases=[]; stats=defaultdict(int)
    for uid,u in users.items():
        all_targets={i for i,r in u[split].items() if r==1}
        known=set(u['train']) if split=='test' else set(u['history'])|set(u['attraction'])
        stats['users_total']+=1;stats['positive_targets_total']+=len(all_targets)
        in_catalog={i for i in all_targets if i in ix}
        stats['targets_outside_catalog']+=len(all_targets-in_catalog)
        unseen=in_catalog-known
        stats['targets_already_seen']+=len(in_catalog-unseen)
        target={ix[i] for i in unseen}
        if not target:
            stats['users_without_eligible_targets']+=1
            continue
        # Пользователи без опорных объектов остаются в оценке с нулем
        # для персонального метода, если нет кандидатов.
        if not user_anchors(u,ix): stats['included_without_anchors']+=1
        cases.append((uid,u,target))
        stats['users_included']+=1;stats['targets_included']+=len(target)
    return cases,pd.Series(dict(stats),dtype='int64')

def candidate_eval(cases,ix,raw,filtered,df,M=200):
    rows=[]
    for label,ls in [('До фильтра',raw),('После фильтра',filtered)]:
        vals=[]; lengths=[]
        for _,u,t in cases:
            p=pool(u,ix,ls,df,'validation')[:M]
            vals.append(len(set(p)&t)/len(t));lengths.append(len(p))
        rows.append({'stage':label,f'Recall@{M}':np.mean(vals),'mean_user_candidates':np.mean(lengths),'users':len(cases)})
    return pd.DataFrame(rows)

def final_eval(cases,ix,filtered,df,catalog,M=200,raw=None):
    pop=np.argsort(-catalog.likes.to_numpy(),kind='stable').tolist()
    methods=['Популярность','i2i: релевантность','i2i: аттрактивность']
    if raw is not None: methods.append('i2i: без фильтра')
    results={m:[] for m in methods}
    for _,u,t in cases:
        seen={ix[i] for i in u['train'] if i in ix}
        p=[b for b in pop if b not in seen][:10]
        # Единый пул M для сравнения: сначала по релевантности, затем
        # внутри того же пула max CatBoost-score по всем опорным объектам.
        r=pool(u,ix,filtered,df,'test')[:M]
        rset=set(r)
        a=[b for b in pool(u,ix,filtered,df,'test','attraction_score') if b in rset]
        recs=[p,r[:10],a[:10]]
        if raw is not None: recs.append(pool(u,ix,raw,df,'test')[:min(M,10)])
        for method,rec in zip(methods,recs):
            labels=[int(b in t) for b in rec]
            results[method].append((ndcg(labels,len(t)),sum(labels)/len(t),len(rec)))
    return pd.DataFrame([{'method':m,'NDCG@10':np.mean(v,axis=0)[0],
                          'Recall@10':np.mean(v,axis=0)[1],'mean_length':np.mean(v,axis=0)[2],
                          'users':len(v)} for m,v in results.items()])
