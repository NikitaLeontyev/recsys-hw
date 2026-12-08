import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

FEATURES=['graph','collab','body_cos','log_anchor_likes','log_candidate_likes',
          'candidate_like_rate','anchor_like_rate']

def top_indices(values,k):
    k=min(k,values.shape[1])
    part=np.argpartition(-values,k-1,axis=1)[:,:k]
    order=np.argsort(-np.take_along_axis(values,part,axis=1),axis=1,kind='stable')
    return np.take_along_axis(part,order,axis=1)

def embed(x, dim, seed):
    n=max(1,min(dim,x.shape[0]-1,x.shape[1]-1))
    return normalize(TruncatedSVD(n_components=n,random_state=seed,n_iter=5).fit_transform(x)).astype('float32')

def pair_cos(x,a,b,chunk=20000):
    out=[]
    for st in range(0,len(a),chunk):
        aa,bb=a[st:st+chunk],b[st:st+chunk]
        out.append(np.asarray(x[aa].multiply(x[bb]).sum(axis=1)).ravel())
    return np.concatenate(out)

def build_pairs(users,catalog,seed=42,graph_k=40,collab_k=25,text_k=25):
    ids=catalog.itemId.tolist()
    ix={v:i for i,v in enumerate(ids)}
    rows,cols=[],[]
    for uidx,u in enumerate(users.values()):
        for i,r in u['history'].items():
            if r==1 and i in ix:
                rows.append(uidx);cols.append(ix[i])
    x=sparse.csr_matrix((np.ones(len(rows),dtype=np.float32),(rows,cols)),shape=(len(users),len(ids)))
    # Граф user–item: двухшаговый случайный переход с нормировкой степени пользователя.
    # Популярные пользователи вносят меньший вклад (resource allocation).
    degree=np.asarray(x.sum(axis=1)).ravel()
    weighted=x.multiply((1/np.maximum(degree,1))[:,None]).tocsr()
    graph=(x.T @ weighted).tocsr()
    diag=np.sqrt(np.maximum(graph.diagonal(),1e-8))
    graph=graph.multiply((1/diag)[:,None]).multiply((1/diag)[None,:]).tocsr()
    graph.setdiag(0);graph.eliminate_zeros()
    body=TfidfVectorizer(min_df=2,max_features=45000,ngram_range=(1,2),dtype=np.float32,sublinear_tf=True).fit_transform(
        (catalog.title+' '+catalog.content).tolist())
    title=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=35000,dtype=np.float32).fit_transform(
        (catalog.title+' '+catalog.title).tolist())
    with threadpool_limits(limits=6):
        collab=embed(x.T,64,seed)
        semantic=embed(body,96,seed)
        parts=[]
        for st in range(0,len(ids),128):
            end=min(st+128,len(ids))
            a0=np.arange(st,end)
            g=graph[st:end].toarray()
            c=collab[st:end]@collab.T
            t=semantic[st:end]@semantic.T
            for z in (g,c,t): z[np.arange(end-st),a0]=-np.inf
            candidates=[top_indices(g,graph_k),top_indices(c,collab_k),top_indices(t,text_k)]
            for j,a in enumerate(a0):
                b=np.unique(np.concatenate([v[j] for v in candidates]))
                b=b[b!=a]
                # Нулевые/отрицательные соседи графа сами по себе не дают кандидата.
                mask=(g[j,b]>0)|(c[j,b]>0)|(t[j,b]>0)
                b=b[mask]
                if len(b):
                    parts.append(np.column_stack((np.full(len(b),a),b,g[j,b],c[j,b],t[j,b])))
        if not parts: raise ValueError('Не удалось построить i2i-списки.')
    arr=np.concatenate(parts)
    a,b=arr[:,:2].astype(np.int32).T
    df=pd.DataFrame({'a':a,'b':b,'graph':arr[:,2].astype('float32'),
                     'collab':arr[:,3].astype('float32'),'teacher_semantic':arr[:,4].astype('float32')})
    df['body_cos']=pair_cos(body,a,b)
    df['teacher_lexical']=pair_cos(title,a,b)
    likes=catalog.likes.to_numpy(); exposure=catalog.exposure.to_numpy()
    df['log_anchor_likes']=np.log1p(likes[a]);df['log_candidate_likes']=np.log1p(likes[b])
    df['candidate_like_rate']=(likes[b]+1)/(exposure[b]+2)
    df['anchor_like_rate']=(likes[a]+1)/(exposure[a]+2)
    # Разметка слабая, по двум независимым представлениям: char-TFIDF заголовка
    # и LSA (текстовый энкодер SVD по TF-IDF). Порог задан заранее.
    df['relevant']=((df.teacher_lexical>=.12)|(df.teacher_semantic>=.55)).astype('int8')
    return df,ix
