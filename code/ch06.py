"""Chapter 6. Contamination and leakage.
Companion code for 'Inspecting LLM Data: What Did the Model Read?'. Recomputes every number in
Chapter 6 and redraws Figures 6.1 to 6.4.
Data: GSM8K (gsm8k_train.parquet, gsm8k_test.parquet), MMLU-Redux 2.0
(mmlu_redux/*.arrow), C4 English validation shard 0 (c4_val_00.json.gz),
databricks-dolly-15k (dolly.jsonl). Embeddings: all-MiniLM-L6-v2 on CPU,
cached as data/cache_ch06_emb_*.npy. The C4 n-gram scan (about 90 seconds)
is cached as data/cache_ch06_c4hits.pkl. Delete the caches to rebuild them."""
import os
ROOT = os.environ.get('EDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import re
import gzip
import json
import glob
import pickle
import collections
from urllib.parse import urlparse
import numpy as np
import pandas as pd
import pyarrow as pa
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, LIGHT

DATA = os.path.join(ROOT, 'data', '')
IMG = os.path.join(ROOT, 'images', '')


# ---------------------------------------------------------------- helpers (6.2)
def norm(t):
    """GPT-3 style words: lowercase, split on whitespace, punctuation removed."""
    return [w for w in (re.sub(r'[^\w]', '', x) for x in t.lower().split()) if w]


def norm_num(t):
    """Same words, every run of digits replaced by 0 (template check)."""
    return [re.sub(r'\d+', '0', w) for w in norm(t)]


def grams(toks, n):
    return {' '.join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def share_found(q, ref, n, f=norm):
    g = grams(f(q), n)
    return len(g & ref) / len(g) if g else np.nan


# ---------------------------------------------------------------- load
tr = pd.read_parquet(DATA + 'gsm8k_train.parquet')
te = pd.read_parquet(DATA + 'gsm8k_test.parquet')
parts = []
for f in sorted(glob.glob(DATA + 'mmlu_redux/*.arrow')):
    t = pa.ipc.open_stream(f).read_all().to_pandas()
    t['subject'] = os.path.basename(f)[:-6]
    parts.append(t)
mm = pd.concat(parts, ignore_index=True)
dl = pd.read_json(DATA + 'dolly.jsonl', lines=True)
print('GSM8K train', len(tr), '| test', len(te), '| MMLU-Redux', len(mm), mm.subject.nunique(),
      'subjects | Dolly', len(dl))

# ---------------------------------------------------------------- 6.2 item length and the n of an n-gram test
L = {k: s.map(lambda x: len(norm(x))) for k, s in
     [('gsm_test', te.question), ('gsm_train', tr.question), ('mmlu', mm.question)]}
for k, v in L.items():
    p5 = np.percentile(v, 5)
    print(f'{k}: median {v.median():.0f} words, 5th percentile {p5:.0f}, min {v.min()},'
          f' under 13 words {(v < 13).sum()} ({(v < 13).mean() * 100:.1f}%),'
          f' under 8 words {(v < 8).sum()} ({(v < 8).mean() * 100:.1f}%),'
          f' GPT-3 rule N = {int(min(13, max(8, p5)))}')

# ---------------------------------------------------------------- 6.3 GSM8K test against GSM8K train
ntrain = {' '.join(norm(q)) for q in tr.question}
print('exact (normalized) test questions found in train:', sum(' '.join(norm(q)) in ntrain for q in te.question))
print('duplicated within test:', te.question.map(lambda q: ' '.join(norm(q))).duplicated().sum(),
      '| within train:', tr.question.map(lambda q: ' '.join(norm(q))).duplicated().sum())
gsm = {}
for label, f in [('words', norm), ('numbers masked', norm_num)]:
    for n in (13, 8):
        ref = set().union(*[grams(f(q), n) for q in tr.question])
        fr = np.array([share_found(q, ref, n, f) for q in te.question])
        gsm[(label, n)] = fr
        print(f'GSM8K test vs train, {label}, {n}-grams: train set {len(ref):,} grams;'
              f' any hit {(fr > 0).sum()} ({(fr > 0).mean() * 100:.2f}%),'
              f' >=50% {(fr >= 0.5).sum()}, >=70% {(fr >= 0.7).sum()}, max {np.nanmax(fr):.3f}')
fr8 = gsm[('words', 8)]
top = int(np.nanargmax(fr8))
ref8 = set().union(*[grams(norm(q), 8) for q in tr.question])
best = max(range(len(tr)), key=lambda j: len(grams(norm(te.question[top]), 8) & grams(norm(tr.question[j]), 8)))
fa = lambda a: a.split('####')[-1].strip()
print(f'highest 8-gram share: test {top} ({fr8[top]:.3f}) against train {best};'
      f' final answers {fa(te.answer[top])} and {fa(tr.answer[best])}')
fm13 = gsm[('numbers masked', 13)]
for i in np.where(fm13 >= 0.5)[0]:
    j = max(range(len(tr)), key=lambda j: len(grams(norm_num(te.question[i]), 13) & grams(norm_num(tr.question[j]), 13)))
    print(f'numbers-masked 13-gram share {fm13[i]:.3f}: test {i} vs train {j},'
          f' answers {fa(te.answer[i])} and {fa(tr.answer[j])}')
# which 8-grams collide most often
M8 = collections.Counter()
for q in te.question:
    for g in grams(norm(q), 8):
        if g in ref8:
            M8[g] += 1
print('distinct colliding 8-grams', len(M8), '| most common:', M8.most_common(3))


# ---------------------------------------------------------------- embeddings (cached)
def embed(name, texts):
    path = DATA + f'cache_ch06_emb_{name}.npy'
    if os.path.exists(path):
        return np.load(path)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu',
                            cache_folder=DATA + 'hf_cache')
    E = m.encode(list(texts), batch_size=128, normalize_embeddings=True,
                 show_progress_bar=False).astype(np.float32)
    np.save(path, E)
    return E


E_te = embed('gsm_test', te.question)
E_tr = embed('gsm_train', tr.question)
E_mm = embed('mmlu', mm.question)
E_dl = embed('dolly_instr', dl.instruction)
nn_te = (E_te @ E_tr.T).max(1)
rng = np.random.default_rng(0)
idx = rng.choice(len(E_tr), len(E_te), replace=False)
S = E_tr[idx] @ E_tr.T
S[np.arange(len(idx)), idx] = -1
nn_tr = S.max(1)
print(f'nearest train neighbor, cosine: test median {np.median(nn_te):.3f}, >=0.9 {(nn_te >= 0.9).sum()},'
      f' max {nn_te.max():.3f} | train-to-train (1,319 sampled) median {np.median(nn_tr):.3f},'
      f' >=0.9 {(nn_tr >= 0.9).sum()}, >=0.95 {(nn_tr >= 0.95).sum()}')
# cosine of the two template pairs found by n-grams
for i, j in [(632, 20), (602, 1314)]:
    print(f'cosine of template pair test {i} / train {j}: {float(E_te[i] @ E_tr[j]):.3f}')

# ---------------------------------------------------------------- 6.4 benchmarks against the C4 shard
items = ([('gsm_test', i, q) for i, q in enumerate(te.question)]
         + [('gsm_train', i, q) for i, q in enumerate(tr.question)]
         + [('mmlu', i, q) for i, q in enumerate(mm.question)])
cache = DATA + 'cache_ch06_c4hits.pkl'
if os.path.exists(cache):
    c4 = pickle.load(open(cache, 'rb'))
else:
    IDX = {n: collections.defaultdict(list) for n in (8, 13)}
    for k, (s, i, q) in enumerate(items):
        for n in (8, 13):
            for g in grams(norm(q), n):
                IDX[n][g].append(k)
    hits = {8: collections.defaultdict(set), 13: collections.defaultdict(set)}
    gram_hits = {8: collections.Counter(), 13: collections.Counter()}
    nwords = 0
    with gzip.open(DATA + 'c4_val_00.json.gz', 'rt') as fh:
        for d_i, line in enumerate(fh):
            toks = norm(json.loads(line)['text'])
            nwords += len(toks)
            for n in (8, 13):
                for g in grams(toks, n):
                    if g in IDX[n]:
                        gram_hits[n][g] += 1
                        for k in IDX[n][g]:
                            hits[n][k].add(d_i)
    c4 = {'items': [(s, i) for s, i, _ in items], 'hits': {n: dict(hits[n]) for n in hits},
          'gram_hits': gram_hits, 'nwords': nwords}
    pickle.dump(c4, open(cache, 'wb'))
urls = []
with gzip.open(DATA + 'c4_val_00.json.gz', 'rt') as fh:
    for line in fh:
        urls.append(json.loads(line)['url'])
print('C4 shard documents', len(urls), '| words', f"{c4['nwords']:,}")
for n in (13, 8):
    h = c4['hits'][n]
    cnt = collections.Counter(items[k][0] for k in h)
    shares = []
    for k in h:
        g = grams(norm(items[k][2]), n)
        shares.append(sum(c4['gram_hits'][n][x] > 0 for x in g) / len(g))
    print(f'C4 shard, {n}-grams: items with any hit {len(h)} {dict(cnt)};'
          f' documents {len(set().union(*h.values())) if h else 0};'
          f' highest share of an item\'s {n}-grams found {max(shares) if shares else 0:.3f};'
          f' items at >=70% {sum(s >= 0.7 for s in shares)}')
print('top colliding 8-grams in C4:', [g for g, _ in c4['gram_hits'][8].most_common(4)])

# MMLU source field: where the questions were found
src = mm.source.fillna('')
http = src.str.startswith('http')


def dom(u):
    h = urlparse(u).netloc.lower()
    return h[4:] if h.startswith('www.') else h


sd = src[http].map(dom)
cd = collections.Counter(dom(u) for u in urls)
print(f'MMLU-Redux questions with a web source URL: {http.sum()} ({http.mean() * 100:.1f}%),'
      f' {sd.nunique()} domains; top: {sd.value_counts().head(4).to_dict()}')
shared = set(sd) & set(cd)
nu = lambda u: u.lower().split('#')[0].rstrip('/').replace('https://', 'http://').replace('://www.', '://')
print(f'domains also in the C4 shard: {len(shared)}; MMLU questions from them {sd.isin(shared).sum()};'
      f' shard documents from them {sum(cd[x] for x in shared)};'
      f' exact same page: {len(set(map(nu, src[http])) & set(map(nu, urls)))}')

# ---------------------------------------------------------------- 6.5 benchmarks against Dolly
IDXd = {n: collections.defaultdict(list) for n in (8, 13)}
for k, (s, i, q) in enumerate(items):
    for n in (8, 13):
        for g in grams(norm(q), n):
            IDXd[n][g].append(k)
for n in (13, 8):
    H = collections.defaultdict(set)
    for r, row in dl.iterrows():
        for fld in ('instruction', 'context', 'response'):
            for g in grams(norm(row[fld]), n):
                for k in IDXd[n].get(g, ()):
                    H[k].add(r)
    cnt = collections.Counter(items[k][0] for k in H)
    print(f'Dolly, {n}-grams: benchmark items with any hit {len(H)} {dict(cnt)},'
          f' Dolly rows {len({r for v in H.values() for r in v})}')
dnorm = set(dl.instruction.map(lambda x: ' '.join(norm(x))))
ex = mm.question.map(lambda x: ' '.join(norm(x))).isin(dnorm)
print('MMLU questions identical (normalized) to a Dolly instruction:', ex.sum(),
      '| their length in words:', L['mmlu'][ex].tolist())
for b, E in [('gsm_test', E_te), ('mmlu', E_mm)]:
    best_c = (E @ E_dl.T).max(1)
    print(f'{b} nearest Dolly instruction: median {np.median(best_c):.3f}, >=0.8 {(best_c >= 0.8).sum()},'
          f' >=0.9 {(best_c >= 0.9).sum()}, >=0.95 {(best_c >= 0.95).sum()}, max {best_c.max():.3f}')
    if b == 'mmlu':
        nn_mm = best_c
    else:
        nn_gd = best_c

# ---------------------------------------------------------------- 6.6 leakage inside Dolly under a random split
nz = lambda s: ' '.join(norm(s))
dl['ni'] = dl.instruction.map(nz)
dl['nic'] = dl.ni + ' || ' + dl.context.map(nz)
test = np.random.default_rng(0).random(len(dl)) < 0.2
print('Dolly random 80/20 split, test rows', test.sum())
for key, lab in [('ni', 'instruction'), ('nic', 'instruction and context')]:
    cross = dl[key][test].isin(set(dl[key][~test]))
    print(f'  test rows whose {lab} also appears in train: {cross.sum()} ({cross.mean() * 100:.2f}%)')
b = (E_dl[test] @ E_dl[~test].T).max(1)
for th in (0.95, 0.9):
    print(f'  test rows with a train instruction at cosine >= {th}: {(b >= th).sum()} ({(b >= th).mean() * 100:.2f}%)')

# ---------------------------------------------------------------- 6.7 what a shard can show
n_shard, n_train, n_val = len(urls), 364_868_892, 364_608
f = n_shard / (n_train + n_val)
print(f'shard share of C4 en (train + validation, card counts): {f * 100:.4f}%; of validation {n_shard / n_val * 100:.1f}%')
for k in (1, 10, 100, 1000):
    print(f'  chance a text with {k} copies in the corpus has one in a random shard this size: {(1 - (1 - f) ** k) * 100:.2f}%')

# ---------------------------------------------------------------- 6.7 the full corpus, for open models: infini-gram counts
# 300 random GSM8K test questions and 300 random MMLU-Redux questions of 13 or more words (seed 0),
# each queried by its last 13 whitespace words, as written, in three infini-gram indexes.
# Counts are cached; the public API (https://api.infini-gram.io/) is queried only for missing ones.
import json, urllib.request
IGC = DATA + 'cache_ch06_infinigram.json'
IG_IDX = ['v4_piletrain_llama', 'v4_dolma-v1_7_llama', 'v4_dclm-baseline_llama']
igc = json.load(open(IGC)) if os.path.exists(IGC) else {}
rng_ig = np.random.default_rng(0)
ig_items = []
for nm_, qs in [('gsm8k_test', te.question), ('mmlu', mm.question)]:
    w_ = qs.str.split()
    for i in rng_ig.choice(np.flatnonzero(w_.str.len() >= 13), 300, replace=False):
        ig_items.append((nm_, int(i), ' '.join(w_.iloc[i][-13:])))
for nm_, i, q in ig_items:
    for ix in IG_IDX:
        key = f'{ix}|{nm_}|{i}'
        if key in igc:
            assert igc[key][0] == q, key
        else:
            req = urllib.request.Request('https://api.infini-gram.io/', json.dumps(
                {'index': ix, 'query_type': 'count', 'query': q}).encode(), {'Content-Type': 'application/json'})
            igc[key] = [q, json.load(urllib.request.urlopen(req, timeout=60))['count']]
json.dump(igc, open(IGC, 'w'))
for ix in IG_IDX:
    for nm_ in ['gsm8k_test', 'mmlu']:
        v = np.array([igc[f'{ix}|{n}|{i}'][1] for n, i, _ in ig_items if n == nm_])
        print(f'6.7 infini-gram {ix} {nm_}: items with a hit {(v > 0).sum()} of {len(v)} ({(v > 0).mean():.1%}), with 10 or more {(v >= 10).sum()}')
# Hits read (December 2026): Dolma 1.7 GSM8K, 4 of 4 sampled are the test problems quoted in papers
# and pages that list benchmark items; Pile MMLU, 5 of 5 are exam-preparation books with the same
# question in five options; DCLM GSM8K, both hits are a blog post on near-duplicate problems and a lesson plan.

# ---------------------------------------------------------------- 6.8 a membership score on WikiMIA, and a blind baseline
from sklearn.metrics import roc_auc_score
wm = pd.read_parquet(DATA + 'wikimia32.parquet')
ym = wm.label.values
print('6.8 WikiMIA length 32: rows', len(wm), '| members (before 2017)', int(ym.sum()), '| non-members (2023 and later)', int((ym == 0).sum()))
cache = DATA + 'cache_mink_pythia160m.npz'
if not os.path.exists(cache):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.manual_seed(0)
    tok_m = AutoTokenizer.from_pretrained('EleutherAI/pythia-160m')
    lm = AutoModelForCausalLM.from_pretrained('EleutherAI/pythia-160m', dtype=torch.float32).eval()
    mean_lp, mink20 = [], []
    with torch.no_grad():
        for s_ in wm.input:
            ids = tok_m(s_, return_tensors='pt').input_ids
            lp = torch.log_softmax(lm(ids).logits[0, :-1], -1).gather(1, ids[0, 1:, None])[:, 0].numpy()
            mean_lp.append(lp.mean())
            k_ = max(1, int(len(lp) * 0.2))
            mink20.append(np.sort(lp)[:k_].mean())
    np.savez(cache, mean_lp=np.array(mean_lp), mink20=np.array(mink20))
z = np.load(cache)
print('6.8 Pythia-160m (trained on the Pile): AUC mean log prob %.3f | AUC Min-20%% Prob %.3f' % (
    roc_auc_score(ym, z['mean_lp']), roc_auc_score(ym, z['mink20'])))
# Min-K%++ (Zhang et al., ICLR 2025): each token's log probability standardized by the mean and
# standard deviation of log probability under the model's own next-token distribution, then the
# mean of the lowest 20%. Cached; a minute or two on a CPU.
cpp = DATA + 'cache_minkpp_pythia160m.npz'
if not os.path.exists(cpp):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok_m = AutoTokenizer.from_pretrained('EleutherAI/pythia-160m')
    lm = AutoModelForCausalLM.from_pretrained('EleutherAI/pythia-160m', dtype=torch.float32).eval()
    mpp = []
    with torch.no_grad():
        for s_ in wm.input:
            ids = tok_m(s_, return_tensors='pt').input_ids
            lsm = torch.log_softmax(lm(ids).logits[0, :-1], -1)
            lp = lsm.gather(1, ids[0, 1:, None])[:, 0]
            pr_ = lsm.exp(); mu = (pr_ * lsm).sum(-1)
            sd = ((pr_ * lsm ** 2).sum(-1) - mu ** 2).clamp_min(1e-12).sqrt()
            zz = ((lp - mu) / sd).numpy()
            mpp.append(np.sort(zz)[:max(1, int(len(zz) * 0.2))].mean())
    np.savez(cpp, minkpp20=np.array(mpp))
print('6.8 Pythia-160m: AUC Min-K%%++ (k = 20%%) %.3f' % roc_auc_score(ym, np.load(cpp)['minkpp20']))
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, StratifiedKFold
blind = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(max_iter=2000, C=10))
pb = cross_val_predict(blind, wm.input, ym, cv=StratifiedKFold(5, shuffle=True, random_state=0), method='predict_proba')[:, 1]
print('6.8 blind baseline, word and word-pair TF-IDF, no model, 5-fold AUC %.3f' % roc_auc_score(ym, pb))
yr = wm.input.str.contains(r'\b202[2-4]\b')
print('6.8 text names a year 2022 to 2024: members %.3f, non-members %.3f, AUC of that one rule %.3f' % (
    yr[ym == 1].mean(), yr[ym == 0].mean(), roc_auc_score(ym, ~yr)))

# ---------------------------------------------------------------- Figure 6.2: which rule flags what
apply()
rules = [('Exact match (normalized)', 0, 'words'),
         ('Any 13-gram (GPT-3 rule)', (gsm[('words', 13)] > 0).sum(), 'words'),
         ('70% of 8-grams (PaLM rule)', (gsm[('words', 8)] >= 0.7).sum(), 'words'),
         ('Any 8-gram', (gsm[('words', 8)] > 0).sum(), 'words'),
         ('Any 13-gram, numbers masked', (gsm[('numbers masked', 13)] > 0).sum(), 'mask'),
         ('70% of 8-grams, numbers masked', (gsm[('numbers masked', 8)] >= 0.7).sum(), 'mask'),
         ('Any 8-gram, numbers masked', (gsm[('numbers masked', 8)] > 0).sum(), 'mask'),
         ('Embedding cosine at least 0.9', int((nn_te >= 0.9).sum()), 'emb')]
fig, ax = new_fig(h=4.4)
ys = np.arange(len(rules))[::-1]
cols = [BLUE if r[2] == 'words' else ORANGE if r[2] == 'mask' else GREEN for r in rules]
ax.barh(ys, [r[1] for r in rules], color=cols, height=0.62)
for y, r in zip(ys, rules):
    ax.text(r[1] + 2, y, f'{r[1]}', va='center', fontsize=10, color='#1b1b1b')
ax.set_yticks(ys, [r[0] for r in rules], fontsize=9.5)
ax.set_xlim(0, 165); ax.set_xlabel('GSM8K test questions flagged (of 1,319)')
ax.grid(axis='y', visible=False)
finish(fig, ax, title='The rule decides the count: 0 to 140 of 1,319',
       subtitle='GSM8K test against train · blue: words, orange: numbers masked, green: embeddings',
       path=IMG + 'ch06_fig_02.png')

# ---------------------------------------------------------------- Figure 6.3: nearest-neighbor cosine
apply()
fig, ax = new_fig(h=4.4)
bins = np.linspace(0.2, 1.0, 41)
for v, c, lab in [(nn_tr, GREY, 'GSM8K train to other train (1,319 sampled)'),
                  (nn_te, BLUE, 'GSM8K test to train'),
                  (nn_gd, GREEN, 'GSM8K test to Dolly instructions'),
                  (nn_mm, ORANGE, 'MMLU-Redux to Dolly instructions')]:
    w = np.ones(len(v)) / len(v) * 100
    ax.hist(v, bins=bins, histtype='step', lw=2.0, color=c, weights=w, label=lab)
ax.vlines(0.9, 0, 15.5, color=GREY, ls='--', lw=1)
ax.set_ylim(0, 21)
ax.text(0.905, 9.5, '0.9', color=GREY, fontsize=9)
ax.set_xlabel('Cosine similarity to the nearest neighbor (all-MiniLM-L6-v2)')
ax.set_ylabel('Share of questions (%)')
ax.legend(fontsize=8.5, loc='upper left', ncol=2)
finish(fig, ax, title='Test questions sit no closer to train than train does to itself',
       subtitle='Nearest-neighbor cosine per question · GSM8K, MMLU-Redux, Dolly instructions',
       path=IMG + 'ch06_fig_03.png')

# ---------------------------------------------------------------- Figure 6.1: short questions escape n-grams
apply()
fig, ax = new_fig(h=4.2)
lm = L['mmlu'].clip(upper=60)
cnts = np.bincount(lm, minlength=61)[1:61]
xs = np.arange(1, 61)
ax.bar(xs, cnts, color=[ORANGE if x < 8 else (LIGHT if x < 13 else BLUE) for x in xs], width=0.85)
ax.axvline(7.5, color=GREY, lw=1, ls='--'); ax.axvline(12.5, color=GREY, lw=1, ls='--')
ymax = cnts.max()
ax.text(30, ymax * 0.80, f'Under 8 words: {(L["mmlu"] < 8).sum():,} ({(L["mmlu"] < 8).mean() * 100:.1f}%),'
        ' no 8-gram', ha='left', va='center', fontsize=10, color=ORANGE)
ax.text(30, ymax * 0.68, f'8 to 12 words: {((L["mmlu"] >= 8) & (L["mmlu"] < 13)).sum():,}, no 13-gram',
        ha='left', va='center', fontsize=10, color='#8a8a7a')
ax.text(30, ymax * 0.56, f'13 words or more: {(L["mmlu"] >= 13).sum():,}', ha='left', va='center',
        fontsize=10, color=BLUE)
ax.set_xlabel('Question length in words (60 or more pooled at 60)')
ax.set_ylabel('MMLU-Redux questions')
finish(fig, ax, title='A third of MMLU questions are too short for a 13-gram test',
       subtitle='MMLU-Redux 2.0, 5,700 questions · a question shorter than n words has no n-gram',
       path=IMG + 'ch06_fig_01.png')


# ---------------------------------------------------------------- Figure 6.4: decision tree
def draw_tree(questions, right_words, leaves, last_leaf, path, title, subtitle, hi=()):
    apply()
    fig, ax = new_fig(h=6.2)
    ax.axis('off'); ax.grid(False); ax.set_xlim(0, 100)
    n_ = len(questions); qx, qw, qh, lx, lw = 1, 40, 12, 56, 43
    ys_ = [88 - i * 18 for i in range(n_)]

    def box(x, y, w, t, fc, tc, ec='none'):
        ax.add_patch(FancyBboxPatch((x, y - qh / 2), w, qh, boxstyle='round,pad=0.3,rounding_size=1.2',
                                    fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y, t, ha='center', va='center', color=tc, fontsize=9, linespacing=1.25)

    def arrow(a, b_, **kw):
        ax.add_patch(FancyArrowPatch(a, b_, arrowstyle='-|>', mutation_scale=12, color=GREY, lw=1.3, **kw))
    other = {'yes': 'no', 'no': 'yes'}
    for i, (q, word, leaf) in enumerate(zip(questions, right_words, leaves)):
        y = ys_[i]
        box(qx, y, qw, q, 'white', '#1b1b1b', ec=BLUE)
        box(lx, y, lw, leaf, ORANGE if i in hi else BLUE, 'white')
        arrow((qx + qw + 0.8, y), (lx - 0.8, y))
        ax.text((qx + qw + lx) / 2, y + 1.6, word, ha='center', va='bottom', fontsize=9, color=GREY)
        if i < n_ - 1:
            arrow((qx + qw / 2, y - qh / 2 - 0.8), (qx + qw / 2, ys_[i + 1] + qh / 2 + 0.8))
            ax.text(qx + qw / 2 + 1.2, (y + ys_[i + 1]) / 2, other[word], fontsize=9, color=GREY, va='center')
    y = ys_[-1] - 18
    arrow((qx + qw / 2, ys_[-1] - qh / 2 - 0.8), (lx - 0.8, y), connectionstyle='angle,angleA=-90,angleB=180,rad=0')
    ax.text(qx + qw / 2 + 1.2, y + 4, other[right_words[-1]], fontsize=9, color=GREY)
    box(lx, y, lw, last_leaf, GREEN, 'white')
    ax.set_ylim(y - 8, 96)
    finish(fig, ax, title=title, subtitle=subtitle, path=path)


draw_tree(['Can you read the training\ndata (or a sample of it)?',
           'Exact or n-gram hits\nafter reading them?',
           'Same template or paraphrase\n(numbers masked, embeddings)?',
           'Items too short for n-grams,\nor taken from the web?',
           'Random split over rows that\nrepeat (same instruction)?'],
          ['no', 'yes', 'yes', 'yes', 'yes'],
          ['Stop trusting the score as is: fresh or\nprivate test; model-side tests (6.7, 6.8)',
           'Fix: drop the items from the test\nor from training; report both (6.3 to 6.5)',
           'Fix: report the score with and\nwithout the flagged items (6.3, 6.5)',
           'Collect more: exact-match and embedding\nchecks, a fresh set (6.2, 6.4, 6.5)',
           'Fix: split by group, dedup\nacross the split first (6.6)'],
          'Go: report the overlap rate with\nthe score and the method (6.9)',
          IMG + 'ch06_fig_04.png', 'Contamination: five questions before trusting a score',
          'A decision tree · after each fix, return to the next question', hi=(0,))

# ---------------------------------------------------------------- 6.3 the 7 masked-number matches, read
tm = fm13 > 0
print('6.3 GSM8K matches with numbers masked (any 13-gram)', tm.sum(), '| without them', (~tm).sum())
# Hand labels from reading the 7 matched pairs (test index): the same problem with new names and numbers,
# against a shared setup sentence followed by a different question.
GSM_SAME_PROBLEM = [602, 632, 824]
GSM_SHARED_SETUP = [106, 581, 974, 1114]
assert sorted(GSM_SAME_PROBLEM + GSM_SHARED_SETUP) == sorted(np.flatnonzero(np.asarray(tm)).tolist())
print('   of them the same problem with new numbers', len(GSM_SAME_PROBLEM), '| shared setup, different question', len(GSM_SHARED_SETUP))
