from __future__ import annotations
import ast
import gzip
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import HistGradientBoostingClassifier
SEED = 42

def read_ratings(path, max_users=1500):
    frame = pd.read_csv(path, compression='gzip', usecols=['userId', 'trainRatings', 'testRatings'], nrows=max_users, dtype={'userId': str})
    rows = []
    for user, train, test in frame.itertuples(index=False, name=None):
        for split, raw in [('train', train), ('test', test)]:
            if not isinstance(raw, str):
                continue
            values = ast.literal_eval(raw)
            for item, rating in values.items():
                if rating in (0, 1):
                    rows.append((str(user), str(item), int(rating), split))
    result = pd.DataFrame(rows, columns=['user', 'item', 'rating', 'split'])
    return result.drop_duplicates(['user', 'item', 'split'], keep='last')

def read_metadata(path, items):
    wanted = set(items)
    result = {}
    chunks = pd.read_csv(path, compression='gzip', usecols=['itemId', 'title'], chunksize=5000, dtype={'itemId': str}, on_bad_lines='skip')
    for chunk in chunks:
        selected = chunk[chunk.itemId.isin(wanted)]
        for item, title in selected[['itemId', 'title']].itertuples(index=False, name=None):
            result[item] = {'title': str(title) if pd.notna(title) else ''}
        if len(result) == len(wanted):
            break
    return result

def text_for_item(meta):
    if meta is None:
        return ''
    if isinstance(meta, str):
        return meta
    if isinstance(meta, list):
        return ' '.join(map(str, meta))
    if isinstance(meta, dict):
        return ' '.join((str(meta.get(k, '')) for k in ('title', 'name', 'text', 'description', 'category', 'categories', 'tags')))
    return str(meta)

def subset_train_only(df, max_users=500, max_items=1000, seed=SEED):
    train = df[df.split == 'train']
    items = set(train.item.value_counts().head(max_items).index)
    activity = train[train.item.isin(items)].groupby('user').size()
    users = set(activity[activity >= 4].sort_values(ascending=False).head(max_users).index)
    keep_train = df[(df.split == 'train') & df.user.isin(users) & df.item.isin(items)]
    keep_test = df[(df.split == 'test') & df.user.isin(users)]
    return pd.concat([keep_train, keep_test], ignore_index=True)


def split_train(df, seed=SEED):
    rng = np.random.default_rng(seed)
    batches = []
    for user, part in df[df.split == 'train'].groupby('user', sort=True):
        indices = part.index.to_numpy().copy()
        rng.shuffle(indices)
        n = len(indices)
        n_val = max(1, int(n * 0.15)) if n >= 5 else 0
        n_attr = max(1, int(n * 0.2)) if n >= 4 else 0
        split = ['base'] * (n - n_val - n_attr) + ['attr'] * n_attr + ['val'] * n_val
        batches.extend(zip(indices, split))
    groups = pd.Series(dict(batches), name='part')
    out = df.copy()
    out['part'] = out.index.map(groups)
    out.loc[out.split == 'test', 'part'] = 'test'
    return out

def lightgcn_neighbors(mat, k=50, seed=SEED, factors=32, epochs=4):
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    n_users, n_items = mat.shape
    users, items = mat.nonzero()
    nodes = n_users + n_items
    degrees = np.r_[np.asarray(mat.sum(axis=1)).ravel(),
                    np.asarray(mat.sum(axis=0)).ravel()].astype(np.float32)
    scale = 1 / np.sqrt(np.maximum(degrees, 1))
    row = np.r_[users, n_users + items]
    col = np.r_[n_users + items, users]
    val = scale[row] * scale[col]
    indices = torch.tensor(np.vstack([row, col]), dtype=torch.long)
    adjacency = torch.sparse_coo_tensor(
        indices, torch.tensor(val, dtype=torch.float32), (nodes, nodes)
    ).coalesce()
    embeddings = torch.nn.Embedding(nodes, factors)
    torch.nn.init.normal_(embeddings.weight, std=0.1)
    optimizer = torch.optim.Adam(embeddings.parameters(), lr=0.025)
    rng = np.random.default_rng(seed)
    users = np.asarray(users)
    items = np.asarray(items)
    for _ in range(epochs):
        optimizer.zero_grad()
        layers = [embeddings.weight]
        for _ in range(2):
            layers.append(torch.sparse.mm(adjacency, layers[-1]))
        representations = torch.stack(layers).mean(dim=0)
        chosen = rng.integers(len(users), size=min(6000, max(1000, len(users))))
        u = users[chosen]
        i = items[chosen]
        neg = rng.integers(n_items, size=len(chosen))
        collision = np.asarray(mat[u, neg]).ravel() > 0
        attempts = 0
        while collision.any() and attempts < 25:
            neg[collision] = rng.integers(n_items, size=collision.sum())
            collision = np.asarray(mat[u, neg]).ravel() > 0
            attempts += 1
        good = ~collision
        u = torch.tensor(u[good], dtype=torch.long)
        i = torch.tensor(i[good], dtype=torch.long)
        neg = torch.tensor(neg[good], dtype=torch.long)
        scores_pos = (representations[u] * representations[n_users + i]).sum(dim=1)
        scores_neg = (representations[u] * representations[n_users + neg]).sum(dim=1)
        loss = torch.nn.functional.softplus(scores_neg - scores_pos).mean()
        loss = loss + 1e-4 * embeddings.weight.square().mean()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        layers = [embeddings.weight]
        for _ in range(2):
            layers.append(torch.sparse.mm(adjacency, layers[-1]))
        final = torch.stack(layers).mean(dim=0)[n_users:].numpy()
    final /= np.maximum(np.linalg.norm(final, axis=1, keepdims=True), 1e-9)
    similarities = final @ final.T
    result = {}
    for idx in range(n_items):
        sims = similarities[idx].copy()
        sims[idx] = -np.inf
        near = np.argsort(-sims)[:k]
        result[idx] = [(int(j), float(sims[j])) for j in near if sims[j] > 0]
    return result


class I2I:

    def __init__(self, k=50, seed=SEED):
        self.k = k
        self.seed = seed

    def fit(self, history, metadata, max_features=12000):
        self.items = sorted(set(history.item) | set(metadata))
        self.items = sorted(set(history.item))
        self.item_to_i = {x: j for j, x in enumerate(self.items)}
        self.users = sorted(history.user.unique())
        user_to_i = {x: j for j, x in enumerate(self.users)}
        positive = history[history.rating == 1]
        mat = sparse.csr_matrix((np.ones(len(positive), dtype=np.float32), (positive.user.map(user_to_i), positive.item.map(self.item_to_i))), shape=(len(self.users), len(self.items)))
        mat.data[:] = 1.0
        co = (mat.T @ mat).tocsr()
        popularity = np.asarray(mat.sum(axis=0)).ravel()
        co.setdiag(0)
        co.eliminate_zeros()
        self.popularity = popularity
        self.collab = {}
        for idx in range(len(self.items)):
            start, end = co.indptr[idx:idx + 2]
            j = co.indices[start:end]
            values = co.data[start:end] / np.sqrt(np.maximum(popularity[idx] * popularity[j], 1))
            values *= co.data[start:end] / (co.data[start:end] + 10.0)
            keep = np.argsort(-values)[:self.k]
            self.collab[idx] = [(int(j[t]), float(values[t])) for t in keep if values[t] > 0]
        self.graph = lightgcn_neighbors(mat, k=self.k, seed=self.seed)
        texts = [text_for_item(metadata.get(item)) for item in self.items]
        self.texts = texts
        self.vectorizer = TfidfVectorizer(max_features=max_features, min_df=1, ngram_range=(1, 2), dtype=np.float32)
        if not any((t.strip() for t in texts)):
            raise ValueError('Метаданные не содержат текста: для контентного генератора необходимы признаки')
        self.tfidf = self.vectorizer.fit_transform([t or 'пусто' for t in texts])
        n = len(self.items)
        if min(self.tfidf.shape) >= 3:
            dims = min(64, min(self.tfidf.shape) - 1)
            vectors = TruncatedSVD(n_components=dims, random_state=self.seed).fit_transform(self.tfidf)
        else:
            vectors = self.tfidf.toarray()
        vectors = np.asarray(vectors, np.float32)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-08)
        self.vectors = vectors
        try:
            import hnswlib
            self.index = hnswlib.Index(space='cosine', dim=vectors.shape[1])
            self.index.init_index(max_elements=n, ef_construction=100, M=16, random_seed=self.seed)
            self.index.add_items(vectors, np.arange(n))
            self.index.set_ef(max(60, self.k * 2))
            self.method = 'HNSW (hnswlib)'
        except ImportError:
            from sklearn.neighbors import NearestNeighbors
            self.index = NearestNeighbors(metric='cosine', algorithm='brute').fit(vectors)
            self.method = 'exact sklearn fallback (install hnswlib for HNSW)'
        self.content = {}
        query_k = min(n, self.k + 1)
        if self.method.startswith('HNSW'):
            inds, dist = self.index.knn_query(vectors, k=query_k)
        else:
            dist, inds = self.index.kneighbors(vectors, n_neighbors=query_k)
        for i in range(n):
            self.content[i] = [(int(j), float(max(0, 1 - d))) for j, d in zip(inds[i], dist[i]) if j != i][:self.k]
        return self

    def pairs(self, length=30):
        rows = []
        for origin, oid in enumerate(self.items):
            seen = defaultdict(lambda: [0., 0., 0., 0., 0., 0.])
            for j, score in self.collab[origin][:length]:
                seen[j][0] = score
                seen[j][3] = 1.
            for j, score in self.content[origin][:length]:
                seen[j][1] = score
                seen[j][4] = 1.
            for j, score in self.graph[origin][:length]:
                seen[j][2] = score
                seen[j][5] = 1.
            for j, values in seen.items():
                rows.append((oid, self.items[j], *values))
        return pd.DataFrame(rows, columns=[
            'source', 'candidate', 'cf', 'content', 'graph',
            'from_cf', 'from_content', 'from_graph'
        ])

    def text_similarity(self, sources, candidates):
        a = np.array([self.item_to_i[x] for x in sources])
        b = np.array([self.item_to_i[x] for x in candidates])
        return np.asarray(self.tfidf[a].multiply(self.tfidf[b]).sum(axis=1)).ravel()

def fit_relevance(i2i, pairs, seed=SEED):
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import precision_score, recall_score
    frame = pairs.copy()
    frame['lexical_teacher'] = i2i.text_similarity(frame.source, frame.candidate)
    cutoff = max(0.1, float(frame.lexical_teacher.quantile(0.75)))
    frame['label'] = (frame.lexical_teacher >= cutoff).astype(int)
    features = ['cf', 'content', 'graph', 'from_cf', 'from_content', 'from_graph']
    if frame.label.nunique() != 2 or len(frame) < 20:
        frame['relevance_score'] = frame['content'].to_numpy()
        return (None, frame, {'mode': 'content score fallback', 'threshold': cutoff})
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(frame, groups=frame.source))
    if len(set(frame.iloc[tr].label)) < 2:
        frame['relevance_score'] = frame['content'].to_numpy()
        return (None, frame, {'mode': 'content score fallback: one class in train', 'threshold': cutoff})
    model = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=15, l2_regularization=1.0, random_state=seed)
    model.fit(frame.iloc[tr][features], frame.iloc[tr].label)
    probs = model.predict_proba(frame.iloc[va][features])[:, 1]
    y_hat = probs >= 0.5
    check = {'mode': 'HGB', 'threshold': cutoff, 'precision': float(precision_score(frame.iloc[va].label, y_hat, zero_division=0)), 'recall': float(recall_score(frame.iloc[va].label, y_hat, zero_division=0))}
    frame['relevance_score'] = model.predict_proba(frame[features])[:, 1]
    return (model, frame, check)

def candidate_rows(history, pairs, length=30, top_m=120):
    src = pairs.groupby('source', sort=False)
    bysrc = {k: v for k, v in src}
    out = []
    for user, part in history.groupby('user'):
        seen = set(part.item)
        positives = part.loc[part.rating == 1, 'item'].tolist()
        if not positives:
            continue
        summary = {}
        for origin in positives[-20:]:
            if origin not in bysrc:
                continue
            for row in bysrc[origin].itertuples(index=False):
                item = row.candidate
                if item in seen:
                    continue
                rec = summary.setdefault(item, [0.] * 8)
                rec[0] = max(rec[0], row.cf)
                rec[1] = max(rec[1], row.content)
                rec[2] = max(rec[2], row.graph)
                rec[3] = max(rec[3], row.relevance_score)
                rec[4] += 1.
                rec[5] = max(rec[5], row.from_cf)
                rec[6] = max(rec[6], row.from_content)
                rec[7] = max(rec[7], row.from_graph)
        for item, vals in sorted(summary.items(), key=lambda p: -(p[1][0] + p[1][1] + p[1][2]))[:top_m]:
            out.append((user, item, *vals, len(positives)))
    return pd.DataFrame(out, columns=['user', 'item', 'cf', 'content', 'graph', 'relevance', 'support',
                                 'from_cf', 'from_content', 'from_graph', 'history_len'])
ATTR_FEATURES = ['cf', 'content', 'graph', 'relevance', 'support',
                 'from_cf', 'from_content', 'from_graph', 'history_len', 'popularity']

def add_features(candidates, generator):
    x = candidates.copy()
    if x.empty:
        x['popularity'] = pd.Series(dtype=float)
        return x
    x['popularity'] = np.log1p(x.item.map({s: float(p) for s, p in zip(generator.items, generator.popularity)}).fillna(0))
    return x

def attractiveness_examples(history, labels, pairs, generator, negative_limit=4):
    source = pairs.groupby('source', sort=False)
    pair_map = {s: g.set_index('candidate') for s, g in source}
    histories = {u: g for u, g in history.groupby('user')}
    records = []
    for user, lab in labels.groupby('user'):
        h = histories.get(user)
        if h is None:
            continue
        positives = h.loc[h.rating == 1, 'item'].tolist()[-20:]
        if not positives:
            continue
        for item, rating in lab[['item', 'rating']].itertuples(index=False):
            scores = []
            for src in positives:
                pair = pair_map.get(src)
                if pair is not None and item in pair.index:
                    vals = pair.loc[item]
                    scores.append(vals)
            if not scores:
                continue
            records.append((
                user, item,
                max(float(q.cf) for q in scores),
                max(float(q.content) for q in scores),
                max(float(q.graph) for q in scores),
                max(float(q.relevance_score) for q in scores),
                len(scores),
                max(float(q.from_cf) for q in scores),
                max(float(q.from_content) for q in scores),
                max(float(q.from_graph) for q in scores),
                len(positives), int(rating)
            ))
    cols = ['user', 'item', 'cf', 'content', 'graph', 'relevance', 'support',
            'from_cf', 'from_content', 'from_graph', 'history_len', 'rating']
    return add_features(pd.DataFrame(records, columns=cols), generator)

def train_attractiveness(examples, seed=SEED):
    if examples.empty or examples.rating.nunique() != 2 or len(examples) < 20:
        raise ValueError('Недостаточно размеченных 0/1 пар для attractiveness. Увеличьте подвыборку / длину списков.')
    model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, learning_rate=0.07, random_state=seed)
    model.fit(examples[ATTR_FEATURES], examples.rating)
    return model

def personalized(history, pairs, generator, attractiveness=None, top_m=100, relevance_threshold=0.0, ranking='attractiveness'):
    x = add_features(candidate_rows(history, pairs, top_m=top_m), generator)
    if x.empty:
        return x
    if attractiveness is not None:
        x['attractiveness_score'] = attractiveness.predict_proba(x[ATTR_FEATURES])[:, 1]
    else:
        x['attractiveness_score'] = x['content']
    x = x[x.relevance >= relevance_threshold].copy()
    if ranking == 'attractiveness':
        x['score'] = x['attractiveness_score']
    elif ranking == 'relevance':
        x['score'] = x['relevance']
    else:
        x['score'] = x['content']
    return x.sort_values(['user', 'score'], ascending=[True, False])

def anchor_rankings(history, pairs, generator, attractiveness, threshold=0.,
                    max_sources=8):
    grouped = {source: part for source, part in pairs.groupby('source', sort=False)}
    rows = []
    for user, history_user in history.groupby('user'):
        known = set(history_user.item)
        sources = list(dict.fromkeys(history_user.loc[history_user.rating == 1, 'item']))[-max_sources:]
        for source in sources:
            pair_list = grouped.get(source)
            if pair_list is None:
                continue
            for pair in pair_list.itertuples(index=False):
                if pair.candidate not in known and pair.relevance_score >= threshold:
                    rows.append((
                        user, source, pair.candidate,
                        pair.cf, pair.content, pair.graph, pair.relevance_score, 1.,
                        pair.from_cf, pair.from_content, pair.from_graph, len(sources)
                    ))
    columns = [
        'user', 'source', 'item', 'cf', 'content', 'graph', 'relevance',
        'support', 'from_cf', 'from_content', 'from_graph', 'history_len'
    ]
    frame = add_features(pd.DataFrame(rows, columns=columns), generator)
    if not frame.empty:
        frame['attractiveness'] = attractiveness.predict_proba(frame[ATTR_FEATURES])[:, 1]
    return frame


def grouped_ndcg(anchor_table, validation, k=10):
    targets = validation[validation.rating == 1].groupby('user').item.apply(set).to_dict()
    scores = []
    count = 0
    users = set()
    total_groups = anchor_table.groupby(['user', 'source']).ngroups
    for (user, source), group in anchor_table.groupby(['user', 'source']):
        positive = targets.get(user, set())
        if not positive or not positive.intersection(group.item):
            continue
        users.add(user)
        count += 1
        idcg = sum(1 / np.log2(j + 2) for j in range(min(k, len(positive))))
        row = {}
        for name in ['relevance', 'attractiveness']:
            ranked = group.sort_values(name, ascending=False).item.head(k)
            dcg = sum(1 / np.log2(j + 2) for j, item in enumerate(ranked)
                      if item in positive)
            row[name] = dcg / idcg
        scores.append(row)
    if not scores:
        return {'groups': 0, 'groups_excluded': total_groups, 'users': 0, 'relevance_NDCG@10': np.nan,
                'attractiveness_NDCG@10': np.nan}
    return {'groups': count, 'groups_excluded': total_groups - count, 'users': len(users),
            'relevance_NDCG@10': float(np.mean([x['relevance'] for x in scores])),
            'attractiveness_NDCG@10': float(np.mean([x['attractiveness'] for x in scores]))}


def candidate_recall(candidates, truth, top_m=100):
    positive = truth[truth.rating == 1].groupby('user').item.apply(set).to_dict()
    found = candidates.groupby('user').item.apply(list).to_dict() if not candidates.empty else {}
    recall = [len(set(found.get(user, [])[:top_m]) & targets) / len(targets)
              for user, targets in positive.items()]
    return {'Recall@M': float(np.mean(recall)) if recall else np.nan,
            'users_evaluated': len(recall)}


def evaluate(ranked, truth, k=10):
    positive = truth[truth.rating == 1].groupby('user').item.apply(set).to_dict()
    predictions = ranked.groupby('user').item.apply(list).to_dict() if not ranked.empty else {}
    scores = []
    for user, targets in positive.items():
        pred = predictions.get(user, [])[:k]
        hits = [j for j, item in enumerate(pred) if item in targets]
        recall = len(hits) / len(targets)
        dcg = sum((1 / np.log2(j + 2) for j in hits))
        idcg = sum((1 / np.log2(j + 2) for j in range(min(k, len(targets)))))
        scores.append((recall, dcg / idcg if idcg else 0))
    if not scores:
        return {'Recall@10': np.nan, 'NDCG@10': np.nan, 'users_evaluated': 0}
    return {'Recall@10': float(np.mean([x[0] for x in scores])), 'NDCG@10': float(np.mean([x[1] for x in scores])), 'users_evaluated': len(scores)}

def popularity_baseline(history, generator, limit=10):
    popular = [generator.items[i] for i in np.argsort(-generator.popularity)]
    rows = []
    for u, part in history.groupby('user'):
        seen = set(part.item)
        for rank, item in enumerate((x for x in popular if x not in seen)):
            if rank >= limit:
                break
            rows.append((u, item, limit - rank))
    return pd.DataFrame(rows, columns=['user', 'item', 'score'])
