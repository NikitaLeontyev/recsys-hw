import csv
import gzip
import hashlib
import heapq
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

csv.field_size_limit(100_000_000)
PAIR = re.compile(r"""['"](-?\d+)['"]\s*:\s*(-?\d+)""")

def parse_ratings(s):
    pairs = PAIR.findall(s)
    result = {int(i): int(r) for i, r in pairs}
    if s.strip() != '{}' and not result:
        raise ValueError("Не удалось прочитать словарь оценок")
    return result

def seed_for(value, seed):
    return int.from_bytes(hashlib.blake2b(f'{seed}:{value}'.encode(), digest_size=8).digest(), 'little')

def locate_data(base):
    base = Path(base)
    for p in (base/'data', base/'data'/'zen_dataset', base/'zen_dataset', base):
        if all((p/f).is_file() for f in ('user_ratings.gz', 'item_meta.gz')):
            return p
    raise FileNotFoundError("Положите user_ratings.gz и item_meta.gz в hw2/data/")

def load_users(path, max_users=6000, seed=42, scan_limit=None):
    """Отбор только по train: ≥3 лайков, минимальные стабильные хеши ID.
    scan_limit используется исключительно для проверки кода, не для сдачи.
    """
    heap, all_items, all_train_items = [], set(), set()
    stats = Counter()
    rating_counts = Counter()
    with gzip.open(path/'user_ratings.gz', 'rt', encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            uid = int(row['userId'])
            train = parse_ratings(row['trainRatings'])
            stats['users'] += 1
            stats['train_interactions'] += len(train)
            rating_counts.update(train.values())
            all_items.update(train)
            all_train_items.update(train)
            # Тест здесь учитывается только в общей статистике размера.
            test = parse_ratings(row['testRatings'])
            stats['test_interactions'] += len(test)
            all_items.update(test)
            if sum(r == 1 for r in train.values()) >= 3:
                stats['eligible_by_train'] += 1
                h = seed_for(uid, seed)
                entry = (-h, uid, row['trainRatings'], row['testRatings'])
                if len(heap) < max_users:
                    heapq.heappush(heap, entry)
                elif h < -heap[0][0]:
                    heapq.heapreplace(heap, entry)
            if scan_limit and stats['users'] >= scan_limit:
                break
    stats['items'] = len(all_items)
    stats['train_items'] = len(all_train_items)
    users = {}
    for _, uid, tr, te in sorted(heap, key=lambda x: x[1]):
        users[uid] = {'train':parse_ratings(tr), 'test':parse_ratings(te)}
    selected = Counter(users=len(users))
    items, tr_items = set(), set()
    for u in users.values():
        selected['train_interactions'] += len(u['train'])
        selected['test_interactions'] += len(u['test'])
        tr_items.update(u['train'])
        items.update(u['train']); items.update(u['test'])
    selected['items'], selected['train_items'] = len(items), len(tr_items)
    return users, pd.DataFrame([dict(stats), dict(selected)], index=['До отбора','После отбора']), rating_counts

def split_users(users, seed=42):
    """Стратифицированный случайный split внутри пользователя, 60/20/20.
    Меток времени в исходных словарях нет. Никакие test-оценки не меняются.
    """
    out = {}
    for uid, u in users.items():
        rng = np.random.default_rng(seed_for(uid, seed))
        h, a, v = {}, {}, {}
        for rating in sorted(set(u['train'].values())):
            ids = np.array(sorted(i for i,r in u['train'].items() if r==rating), dtype=np.int64)
            rng.shuffle(ids)
            n = len(ids)
            nh = max(1, int(n*.6)) if n else 0
            na = max(1, int(n*.2)) if n-nh>=2 else max(0,n-nh)
            for dest, chunk in [(h,ids[:nh]),(a,ids[nh:nh+na]),(v,ids[nh+na:])]:
                dest.update((int(i),rating) for i in chunk)
        out[uid] = dict(history=h, attraction=a, validation=v, test=u['test'], train=u['train'])
    return out

def load_catalog(path, users, max_items=12000, min_likes=2):
    likes, exposure = Counter(), Counter()
    for u in users.values():
        exposure.update(u['history'].keys())
        likes.update(i for i,r in u['history'].items() if r==1)
    wanted = {i for i,n in likes.items() if n>=min_likes}
    metadata = {}
    with gzip.open(path/'item_meta.gz','rt',encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            i=int(r['itemId'])
            if i in wanted:
                title=(r['title'] or '').strip()
                body=(r['content'] or '').strip()
                if title or body:
                    metadata[i]=(title,body[:3500])
    ids=sorted(metadata, key=lambda i:(-likes[i],i))[:max_items]
    if len(ids)<10:
        raise ValueError('Слишком мало объектов в каталоге: увеличьте выборку.')
    df=pd.DataFrame([(i,*metadata[i],likes[i],exposure[i]) for i in ids],
                    columns=['itemId','title','content','likes','exposure'])
    return df, {'history_items':len(exposure),'history_positive_items':len(likes),
                'above_min_likes':len(wanted),'with_metadata':len(metadata),'catalog_items':len(df)}
