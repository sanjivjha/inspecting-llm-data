"""Chapter 4. Reading a corpus.
Companion code for 'Inspecting LLM Data: What Did the Model Read?'. Recomputes every number in Chapter 4
and redraws Figures 4.1 to 4.5. Section 4.8 reads Dolly (dolly.jsonl)
as a retrieval corpus; its embeddings are cached in data/cache_ch04_rag.pkl.
Data: C4 English validation shard 0 (allenai/c4, ODC-BY), 45,576 documents.
Token counts use tiktoken cl100k_base. The embedding sample (3,000 documents,
all-MiniLM-L6-v2 on CPU) is cached in data/cache_ch04_*; it takes about 5 minutes
to rebuild on two CPU cores.
"""
import os
ROOT = os.environ.get('EDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import re
from collections import Counter
from urllib.parse import urlparse
import numpy as np
import pandas as pd
import tiktoken
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 20)
DATA = os.path.join(ROOT, 'data', '')
IMG = os.path.join(ROOT, 'images', '')
ENC = tiktoken.get_encoding('cl100k_base')

c4 = pd.read_json(DATA + 'c4_val_00.json.gz', lines=True)
N = len(c4)
print('documents', N, '| columns', list(c4.columns))
c4['host'] = c4.url.map(lambda u: urlparse(u).netloc.lower())
c4['dom'] = c4.host.str.removeprefix('www.')
c4['tld'] = c4.host.str.rsplit('.', n=1).str[-1]
c4['tok'] = [len(x) for x in ENC.encode_ordinary_batch(c4.text.tolist())]
TOK = c4.tok.sum()

# ---------------------------------------------------------------- 4.1 what the filters left
print('\n4.1 C4 filter checks on the shard')
lines = pd.Series([x for t in c4.text for x in t.split('\n')])
nw = lines.str.split().str.len()
print('  lines', len(lines), '| with fewer than 5 words', int((nw < 5).sum()),
      '| not ending in . ! ? or a closing quote', int((~lines.str.rstrip().str[-1].isin(list('.!?"'))).sum()))
for pat, cs in [('{', True), ('lorem ipsum', False), ('javascript', False), ('terms of use', False),
                ('privacy policy', False), ('cookie policy', False), ('uses cookies', False),
                ('use of cookies', False), ('use cookies', False), ('[citation needed]', False),
                ('cookie', False)]:
    print(f'  documents containing {pat!r}:', int(c4.text.str.contains(pat, case=cs, regex=False).sum()))
print('  lines repeated anywhere in the shard', int(lines.str.strip().duplicated().sum()))
nsent = c4.text.str.count(r'[.!?]["\']?(\s|$)')
print('  documents with fewer than 3 sentence ends (simple count)', int((nsent < 3).sum()))
print('  shortest document in characters', c4.text.str.len().min(), '| in tokens', c4.tok.min())

# ---------------------------------------------------------------- 4.2 where the text comes from
vc = c4.dom.value_counts()
print('\n4.2 distinct host names (www. removed)', len(vc), '| with one document', int((vc == 1).sum()),
      f'({(vc == 1).mean():.1%})', '| top 10 hold', f'{vc.head(10).sum() / N:.2%}', 'of documents; top 100',
      f'{vc.head(100).sum() / N:.2%}')
print('  top hosts by documents', vc.head(8).to_dict())
tdv = c4.groupby('dom').tok.sum().sort_values(ascending=False)
print('  top hosts by tokens', {k: f'{v / TOK:.2%} ({vc[k]} docs)' for k, v in tdv.head(6).items()})
print('  top 10 hosts by tokens hold', f'{tdv.head(10).sum() / TOK:.2%}', 'of tokens; top 100', f'{tdv.head(100).sum() / TOK:.2%}')
k10 = int(np.ceil(0.10 * len(tdv)))
print('  EU template domain list: top 10% of hosts by tokens =', k10, 'hosts,', f'{tdv.head(k10).sum() / TOK:.1%} of tokens,',
      f'{c4.dom.isin(tdv.index[:k10]).mean():.1%} of documents; smallest host on the list', int(tdv.iloc[k10 - 1]), 'tokens')
print('  patents.google.com rank by documents', int((vc > vc['patents.google.com']).sum()) + 1,
      '| tied with', int((vc == vc['patents.google.com']).sum()) - 1, 'others')
tv = c4.tld.value_counts(normalize=True)
print('  top-level domains', len(tv), '| shares', (tv.head(10) * 100).round(2).to_dict())
tt = c4.groupby('tld').tok.sum() / TOK
print('  token shares: com', f'{tt["com"]:.2%}', 'org', f'{tt["org"]:.2%}', 'gov', f'{tt["gov"]:.2%}',
      'edu', f'{tt["edu"]:.2%}')
wiki = c4.dom.str.endswith('wikipedia.org')
print('  wikipedia documents', int(wiki.sum()), f'tokens {c4.tok[wiki].sum() / TOK:.2%}')

# ---------------------------------------------------------------- 4.3 length in tokens
t = c4.tok
print('\n4.3 tokens (cl100k) total', int(TOK), '| mean', round(t.mean(), 1), '| median', int(t.median()),
      '| p10', int(t.quantile(.1)), '| p90', int(t.quantile(.9)), '| p99', int(t.quantile(.99)), '| max', int(t.max()))
print('  characters per token', round(c4.text.str.len().sum() / TOK, 2))
s = t.sort_values(ascending=False).values
print('  longest 1% of documents hold', f'{s[:N // 100].sum() / TOK:.1%}', 'of tokens; longest 10%',
      f'{s[:N // 10].sum() / TOK:.1%}')
for L in [512, 2048, 8192]:
    m = t > L
    print(f'  documents over {L} tokens: {m.sum()} ({m.mean():.1%}), holding {t[m].sum() / TOK:.1%} of tokens;'
          f' tokens beyond {L} if cut there {(t[m] - L).sum() / TOK:.1%}')

# ---------------------------------------------------------------- 4.4 timestamps
ts = pd.to_datetime(c4.timestamp)
print('\n4.4 timestamps', ts.min(), 'to', ts.max(), '| distinct days', ts.dt.date.nunique())
print('  documents per day', ts.dt.date.value_counts().sort_index().to_dict())
yr = c4.url.str.extract(r'/((?:19|20)\d\d)/')[0].dropna().astype(int)
print('  URLs with a /YYYY/ path segment', len(yr), f'({len(yr) / N:.1%})', '| years 2019:', int((yr == 2019).sum()),
      '| 2018:', int((yr == 2018).sum()), '| before 2015:', int((yr < 2015).sum()), '| median', int(yr.median()))

# ---------------------------------------------------------------- 4.5 Gopher quality and repetition rules
STOP = {'the', 'be', 'to', 'of', 'and', 'that', 'have', 'with'}


def quality(text):
    w = text.split(); ls = text.split('\n'); n = len(w)
    r = {'Word count outside 50 to 100,000': not (50 <= n <= 100000)}
    ml = np.mean([len(x) for x in w]) if n else 0
    r['Mean word length outside 3 to 10'] = not (3 <= ml <= 10)
    r['Hash or ellipsis over 0.1 per word'] = (text.count('#') / max(n, 1) > 0.1) or \
        ((text.count('...') + text.count('…')) / max(n, 1) > 0.1)
    r['Over 90% of lines start with a bullet'] = np.mean([x.lstrip().startswith(('•', '-', '*', '·')) for x in ls]) > 0.9
    r['Over 30% of lines end in an ellipsis'] = np.mean([x.rstrip().endswith(('...', '…')) for x in ls]) > 0.3
    r['Under 80% of words have a letter'] = (np.mean([bool(re.search(r'[^\W\d_]', x)) for x in w]) < 0.8) if n else True
    r['Fewer than 2 of 8 stop words'] = len(STOP & {x.lower().strip('.,!?;:"\'()') for x in w}) < 2
    return r


def repetition(text):
    w = text.split(); n = len(w); out = {}
    tot = sum(len(x) for x in w)
    for k, th in [(2, .20), (3, .18), (4, .16)]:
        c = Counter(tuple(w[i:i + k]) for i in range(n - k + 1))
        g_, f = c.most_common(1)[0] if c else ((), 0)
        out[f'top {k}-gram'] = bool(c) and f > 1 and sum(len(x) for x in g_) * f / tot > th
    for k, th in zip(range(5, 11), [.15, .14, .13, .12, .11, .10]):
        c = Counter(tuple(w[i:i + k]) for i in range(n - k + 1))
        cov = np.zeros(n, bool)
        for i in range(n - k + 1):
            if c[tuple(w[i:i + k])] > 1:
                cov[i:i + k] = True
        out[f'duplicate {k}-grams'] = tot > 0 and sum(len(x) for x, cv in zip(w, cov) if cv) / tot > th
    return out


GQ = DATA + 'cache_ch04_gopher_all.parquet'
if not os.path.exists(GQ):
    Q = pd.DataFrame([quality(x) for x in c4.text])
    R = pd.DataFrame([repetition(x) for x in c4.text]).astype(bool)
    pd.concat([Q, R], axis=1).to_parquet(GQ)
G = pd.read_parquet(GQ)
qcols = list(G.columns[:7]); rcols = list(G.columns[7:])
anyq, anyr = G[qcols].any(axis=1), G[rcols].any(axis=1)
print('\n4.5 Gopher rules on the C4 shard')
print('  quality rules', G[qcols].sum().to_dict())
print('  repetition rules', G[rcols].sum().to_dict())
print('  any quality rule', int(anyq.sum()), f'({anyq.mean():.1%})', '| any repetition rule', int(anyr.sum()),
      f'({anyr.mean():.1%})', '| either', int((anyq | anyr).sum()), f'({(anyq | anyr).mean():.1%})',
      '| tokens in flagged documents', f'{c4.tok[anyq | anyr].sum() / TOK:.1%}')
wc = G['Word count outside 50 to 100,000']
st = G['Fewer than 2 of 8 stop words']
print('  stop-word rule fails', int(st.sum()), '| of them with 50 words or more', int((st & ~wc).sum()))
print('  under 50 words: documents', int(wc.sum()), f'tokens {c4.tok[wc].sum() / TOK:.2%}')
wpl = pd.Series([np.mean([len(x.split()) for x in t_.split('\n')]) for t_ in c4.text])
print('  mean words per line, median over documents', round(wpl.median(), 1), '| line words median', int(nw.median()))

# language check on a sample (lingua)
LG = DATA + 'cache_ch04_lingua.parquet'
if not os.path.exists(LG):
    from lingua import LanguageDetectorBuilder
    det = LanguageDetectorBuilder.from_all_languages().with_preloaded_language_models().build()
    idx = np.random.default_rng(1).choice(N, 2000, replace=False)
    res = []
    for i in idx:
        cv = det.compute_language_confidence_values(c4.text[i][:1000])
        res.append((i, cv[0].language.name, cv[0].value))
    pd.DataFrame(res, columns=['i', 'lang', 'conf']).to_parquet(LG)
lg = pd.read_parquet(LG)
print('  lingua on 2,000 sampled documents (first 1,000 characters): English', int((lg.lang == 'ENGLISH').sum()),
      '| other', int((lg.lang != 'ENGLISH').sum()), '| of those with confidence under 0.5',
      int(((lg.lang != 'ENGLISH') & (lg.conf < 0.5)).sum()))

# ---------------------------------------------------------------- 4.6 topics from embeddings
IDX = DATA + 'cache_ch04_sample_idx.npy'
EMB = DATA + 'cache_ch04_c4_emb.npy'
if not os.path.exists(EMB):
    from sentence_transformers import SentenceTransformer
    idx = np.random.default_rng(0).choice(N, 3000, replace=False); idx.sort(); np.save(IDX, idx)
    mdl = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu', cache_folder=DATA + 'hf_cache')
    np.save(EMB, mdl.encode([x[:2000] for x in c4.text.values[idx]], batch_size=32, normalize_embeddings=True,
                            show_progress_bar=False).astype(np.float32))
idx, E = np.load(IDX), np.load(EMB)
print('\n4.6 embedding sample', E.shape, '| model all-MiniLM-L6-v2, inputs cut to 256 word pieces')
ks = [5, 8, 10, 12, 15, 20]
sil = [silhouette_score(E, KMeans(k, n_init=10, random_state=0).fit(E).labels_) for k in ks]
rng = np.random.default_rng(0)
Eshuf = np.column_stack([rng.permutation(E[:, j]) for j in range(E.shape[1])])
sil0 = [silhouette_score(Eshuf, KMeans(k, n_init=10, random_state=0).fit(Eshuf).labels_) for k in ks]
print('  silhouette by k', dict(zip(ks, np.round(sil, 4))), '| same with columns shuffled', dict(zip(ks, np.round(sil0, 4))))
labs = [KMeans(10, n_init=10, random_state=s).fit(E).labels_ for s in range(5)]
ari = [adjusted_rand_score(labs[0], l) for l in labs[1:]]
print('  k=10, adjusted Rand index of seeds 1 to 4 against seed 0', np.round(ari, 3))
lab = labs[0]
tv_ = TfidfVectorizer(stop_words='english', min_df=5, max_df=0.5)
X = tv_.fit_transform([x[:2000] for x in c4.text.values[idx]]); voc = np.array(tv_.get_feature_names_out())
clusters = []
for c_ in np.argsort(-np.bincount(lab)):
    m = lab == c_
    sc = np.asarray(X[m].mean(0)).ravel() - np.asarray(X[~m].mean(0)).ravel()
    words = ', '.join(voc[np.argsort(-sc)[:6]])
    clusters.append((int(m.sum()), words))
    print(f'  cluster of {m.sum()} ({m.mean():.1%}): {words}')

# ---------------------------------------------------------------- 4.5 a model-based quality filter on the 4.6 sample
# FineWeb-Edu classifier (HuggingFaceFW/fineweb-edu-classifier, Apache 2.0): a regression head on
# Snowflake arctic-embed, trained on Llama-3-70B-Instruct ratings of educational value, 0 to 5.
# Scores for the 3,000 sampled documents are cached; about 25 minutes on two CPU cores.
FW = DATA + 'cache_ch04_fwedu.npy'
if not os.path.exists(FW):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    nm_ = 'HuggingFaceFW/fineweb-edu-classifier'
    tk_ = AutoTokenizer.from_pretrained(nm_, cache_dir=DATA + 'hf_cache')
    md_ = AutoModelForSequenceClassification.from_pretrained(nm_, cache_dir=DATA + 'hf_cache').eval()
    enc_ = [tk_(t, truncation=True)['input_ids'] for t in c4.text.values[idx]]
    order = np.argsort([len(e) for e in enc_]); fw = np.zeros(len(idx))
    with torch.inference_mode():
        for s_ in range(0, len(idx), 16):
            ii = order[s_:s_ + 16]
            b_ = tk_.pad({'input_ids': [enc_[i] for i in ii]}, return_tensors='pt')
            fw[ii] = md_(**b_).logits.squeeze(-1).float().numpy()
    np.save(FW, fw)
fw = np.load(FW)
fwi = np.clip(np.round(fw), 0, 5).astype(int)
gop = (anyq | anyr).values[idx]
print('\n4.5 FineWeb-Edu scores on the 3,000-document sample: int score counts', dict(zip(*np.unique(fwi, return_counts=True))),
      '| median raw score', round(float(np.median(fw)), 2))
keep_m, keep_g = fwi >= 3, ~gop
print('  kept by the model (int score >= 3)', int(keep_m.sum()), f'({keep_m.mean():.1%})', '| kept by Gopher rules', int(keep_g.sum()),
      f'({keep_g.mean():.1%})', '| kept by both', int((keep_m & keep_g).sum()), '| by neither', int((~keep_m & ~keep_g).sum()))
tok_s = c4.tok.values[idx]
print('  tokens kept: model', f'{tok_s[keep_m].sum() / tok_s.sum():.1%}', '| Gopher', f'{tok_s[keep_g].sum() / tok_s.sum():.1%}')
print('  model score by Gopher verdict: median when Gopher keeps', round(float(np.median(fw[keep_g])), 2),
      '| when Gopher drops', round(float(np.median(fw[gop])), 2))
r_ = pd.Series(fw).corr(pd.Series(c4.tok.values[idx]).map(np.log), method='spearman')
print('  Spearman correlation of score with log length', round(r_, 3))
clab = pd.Series(lab).map({c_: k_ for k_, c_ in enumerate(np.argsort(-np.bincount(lab)))})
print('  share kept by the model, by topic cluster (largest first)', (pd.Series(keep_m).groupby(clab).mean().round(3)).to_dict())
# the two kinds of disagreement, read: all of the first, 10 of the second drawn at random (seed 0)
rs = np.random.default_rng(0)
A_ = np.flatnonzero(keep_m & gop)    # all 5: a patent, a school's assessment policy, a spreadsheet-function list,
                                     # a university training module, a test-preparation page (repetition rules)
B_ = rs.choice(np.flatnonzero(~keep_m & keep_g & (fwi <= 1)), 10, replace=False)
print('  Gopher keeps and model scores 0 or 1:', int((~keep_m & keep_g & (fwi <= 1)).sum()))
# B_, read: two event notices (a book-blog swap, a bodybuilding championship), a forum post, an artist's statement, an accounting firm,
# an office-space advert, a book review, a realtor's credentials, a personal blog, a product description
for nm_, ix_ in [('model keeps, Gopher drops', A_), ('Gopher keeps, model scores 0 or 1', B_)]:
    print(' ', nm_, [(int(idx[i]), round(float(fw[i]), 2), c4.dom.values[idx[i]]) for i in ix_])

# ================================================================ figures
apply()
# Figure 4.2: length distribution and token concentration
fig, (a1, a2) = new_fig(1, 2, w=6.9, h=4.2)
bins = np.logspace(np.log10(5), np.log10(40000), 40)
a1.hist(t, bins=bins, histtype='step', lw=2.2, color=BLUE)
a1.set_xscale('log'); a1.set_xlabel('Tokens per document (cl100k)'); a1.set_ylabel('Documents')
a1.axvline(t.median(), color=GREY, lw=1.2, ls='--')
a1.text(1500, a1.get_ylim()[1] * 0.93, f'median\n{int(t.median())} tokens', fontsize=9.5, color=GREY, va='top')
xs = np.arange(1, N + 1) / N * 100
a2.plot(xs, np.cumsum(s) / TOK * 100, color=ORANGE)
a2.plot([0, 100], [0, 100], color=GREY, lw=1, ls=':')
a2.scatter([10], [s[:N // 10].sum() / TOK * 100], color=ORANGE, zorder=3)
a2.text(13, s[:N // 10].sum() / TOK * 100 - 4, f'longest 10% hold\n{s[:N // 10].sum() / TOK:.0%} of tokens',
        fontsize=9.5, va='top')
a2.set_xlabel('Documents, longest first (%)'); a2.set_ylabel('Share of all tokens (%)')
a2.set_xlim(0, 100); a2.set_ylim(0, 100)
finish(fig, (a1, a2), title='A typical page is short; the tokens sit in long ones',
       subtitle='C4 validation shard 0, 45,576 documents, 20.8 million cl100k tokens',
       path=IMG + 'ch04_fig_02.png')

# Figure 4.1: top hosts by tokens
fig, ax = new_fig()
top = tdv.head(10)[::-1]
ax.barh(range(len(top)), top.values / TOK * 100, color=[ORANGE if k == 'patents.google.com' else BLUE for k in top.index])
ax.set_yticks(range(len(top))); ax.set_yticklabels(top.index)
for y_, k in enumerate(top.index):
    ax.text(top[k] / TOK * 100 + 0.005, y_, f'{vc[k]} doc' + ('s' if vc[k] > 1 else ''), va='center', fontsize=9.5, color=GREY)
ax.grid(axis='y', visible=False)
ax.set_xlim(0, top.max() / TOK * 100 * 1.25)
ax.set_xlabel('Share of all tokens in the shard (%)')
finish(fig, ax, title='No site holds even half a percent of the tokens',
       subtitle=f'C4 validation shard 0, top 10 of {len(vc):,} host names by cl100k tokens',
       path=IMG + 'ch04_fig_01.png')

# Figure 4.3: Gopher rules on a C4 shard
fig, ax = new_fig(h=4.8)
cnt = pd.concat([G[qcols].sum(), G[rcols].sum()])
order = cnt.sort_values()
cols = [BLUE if k in qcols else GREEN for k in order.index]
ax.barh(range(len(order)), order.values / N * 100, color=cols)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order.index, fontsize=9.5)
for y_, v_ in enumerate(order.values):
    ax.text(v_ / N * 100 + 0.1, y_, f'{v_:,}', va='center', fontsize=9, color=GREY)
ax.grid(axis='y', visible=False)
ax.set_xlabel('Documents flagged (% of 45,576)')
ax.set_xlim(0, order.max() / N * 100 * 1.18)
ax.text(0.98, 0.06, 'blue: quality rules\ngreen: repetition rules', transform=ax.transAxes, ha='right',
        fontsize=9.5, color=GREY)
finish(fig, ax, title=f'A second filter rejects {(anyq | anyr).mean():.0%} of what C4 kept',
       subtitle='C4 validation shard 0, Gopher (MassiveText) rules applied as published',
       path=IMG + 'ch04_fig_03.png')

# Figure 4.4: silhouette by k against a shuffled baseline
fig, ax = new_fig()
ax.plot(ks, sil, marker='o', color=BLUE)
ax.plot(ks, sil0, marker='o', color=GREY)
ax.text(ks[-1] + 0.3, sil[-1], 'C4 sample', color=BLUE, va='center', fontsize=10, fontweight='bold')
ax.text(ks[-1] + 0.3, sil0[-1] + 0.002, 'columns\nshuffled', color=GREY, va='bottom', fontsize=10)
ax.axhline(0, color='#8a8a8a', lw=0.8)
ax.set_xlim(4, 23.5); ax.set_xticks(ks)
ax.set_ylim(-0.01, 0.1)
ax.set_xlabel('Number of k-means clusters'); ax.set_ylabel('Silhouette score (cosine on unit vectors)')
finish(fig, ax, title='The topics are a partition, not natural groups',
       subtitle='C4 sample of 3,000 documents, all-MiniLM-L6-v2 embeddings; 1 = tight, 0 = none',
       path=IMG + 'ch04_fig_04.png')

# ================================================================ 4.8 a retrieval corpus is a corpus too
# Dolly's context passages read as a RAG corpus: chunk, profile, deduplicate, test retrieval.
import pickle
from datasketch import MinHash, MinHashLSH
dolly = pd.read_json(DATA + 'dolly.jsonl', lines=True)
rnorm = lambda t: re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', t.lower())).strip()
ctx = dolly[dolly.context != ''].copy()
ctx['pkey'] = ctx.context.map(rnorm)
PS = ctx.drop_duplicates('pkey')[['pkey', 'context']].reset_index(drop=True)
PS['pid'] = np.arange(len(PS))
plen = np.array([len(x) for x in ENC.encode_ordinary_batch(PS.context.tolist())])
print('\n4.8 Dolly context passages', len(ctx), '| distinct after normalizing', len(PS),
      '| passage cl100k tokens: median', np.median(plen), 'p90', np.percentile(plen, 90), 'max', plen.max(),
      '| share over 128 tokens', round((plen > 128).mean(), 3))
SIZE = 128   # chunk size in cl100k tokens: whole sentences packed up to 128; longer sentences cut


def chunk(t):
    out, cur = [], ''
    for s in [s for s in re.split(r'(?<=[.!?])\s+', t.strip()) if s]:
        ids = ENC.encode_ordinary(s)
        while len(ids) > SIZE:
            if cur:
                out.append(cur); cur = ''
            out.append(ENC.decode(ids[:SIZE]).strip()); ids = ids[SIZE:]
        s = ENC.decode(ids).strip()
        if not s:
            continue
        cand = cur + ' ' + s if cur else s
        if cur and len(ENC.encode_ordinary(cand)) > SIZE:
            out.append(cur); cur = s
        else:
            cur = cand
    if cur:
        out.append(cur)
    return out


CH = pd.DataFrame([(p, c) for p, t in zip(PS.pid, PS.context) for c in chunk(t)], columns=['pid', 'text'])
CH['tok'] = [len(x) for x in ENC.encode_ordinary_batch(CH.text.tolist())]
CH['n'] = CH.text.map(rnorm)
per = CH.groupby('pid').size()
print('  chunks', len(CH), '| per passage median', per.median(), 'max', per.max(),
      '| passages in one chunk', int((per == 1).sum()))
print('  chunk tokens p10 / median / p90 / max', np.percentile(CH.tok, [10, 50, 90]).round().tolist(), CH.tok.max(),
      '| under 32 tokens', int((CH.tok < 32).sum()), f'({(CH.tok < 32).mean():.1%})')
print('  exact duplicate chunks after normalizing: in groups', int(CH.n.duplicated(keep=False).sum()),
      '| removable', int(CH.n.duplicated().sum()), '| groups spanning 2+ passages',
      int((CH[CH.n.duplicated(keep=False)].groupby('n').pid.nunique() > 1).sum()))


def mh5(t):
    w = t.split(); m_ = MinHash(num_perm=128, seed=1)
    for j in range(max(1, len(w) - 4)):
        m_.update(' '.join(w[j:j + 5]).encode())
    return m_


def sh5(t):
    w = t.split()
    return {' '.join(w[j:j + 5]) for j in range(max(1, len(w) - 4))}


def near_pairs(texts, thr=0.8):
    ms = [mh5(t) for t in texts]
    lsh = MinHashLSH(threshold=thr, num_perm=128)
    for i, m_ in enumerate(ms):
        lsh.insert(i, m_)
    out = []
    for i, m_ in enumerate(ms):
        for j in lsh.query(m_):
            if j > i and texts[i] != texts[j]:
                a, b = sh5(texts[i]), sh5(texts[j])
                if len(a & b) / len(a | b) >= thr:
                    out.append((i, j))
    return out


cpairs = near_pairs(CH.n.tolist())
ppairs = near_pairs(PS.pkey.tolist())
print('  near-duplicate chunks (5-word shingles, Jaccard >= 0.8, not exact):', len(cpairs), 'pairs,',
      len({x for p in cpairs for x in p}), 'chunks | near-duplicate passages:', len(ppairs), 'pairs,',
      len({x for p in ppairs for x in p}), 'passages')

# retrieval check: closed_qa instructions against all chunks, all-MiniLM-L6-v2, cosine
RAG = DATA + 'cache_ch04_rag.pkl'
cq = dolly[dolly.category == 'closed_qa'].copy()
cq['pid'] = cq.context.map(rnorm).map(dict(zip(PS.pkey, PS.pid)))
from sentence_transformers import SentenceTransformer
st_ = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu',
                          cache_folder=DATA + 'hf_cache')
print('  chunks over the model\'s 256 word pieces', sum(len(st_.tokenizer(t)['input_ids']) > 256 for t in CH.text))
if not os.path.exists(RAG) or len(pickle.load(open(RAG, 'rb'))['chunk_pid']) != len(CH):
    E_ = st_.encode(CH.text.tolist(), batch_size=128, normalize_embeddings=True,
                    show_progress_bar=False).astype(np.float32)
    Q_ = st_.encode(cq.instruction.tolist(), batch_size=128, normalize_embeddings=True,
                    show_progress_bar=False).astype(np.float32)
    pickle.dump({'E': E_, 'Q': Q_, 'chunk_pid': CH.pid.values, 'q_pid': cq.pid.values}, open(RAG, 'wb'))
r = pickle.load(open(RAG, 'rb'))
S_ = r['Q'] @ r['E'].T
rank = np.argsort(-S_, axis=1)[:, :10]
hit = r['chunk_pid'][rank] == r['q_pid'][:, None]
rec = {k: hit[:, :k].any(1).mean() for k in range(1, 11)}
print('  recall@k, k = 1 to 10', [round(rec[k], 4) for k in rec])
print('  closed_qa questions', len(cq), '| recall@1', round(rec[1], 4), '| recall@5', round(rec[5], 4),
      '| recall@10', round(rec[10], 4), '| misses at 5:', int((~hit[:, :5].any(1)).sum()),
      '| misses at 1:', int((~hit[:, 0]).sum()))
own_sets = CH.groupby('pid').n.apply(set)
m1 = ~hit[:, 0]
same_txt = np.array([CH.n.values[rank[i, 0]] in own_sets[r['q_pid'][i]] for i in range(len(cq))])
nd = {(a, b) for a, b in ppairs} | {(b, a) for a, b in ppairs}
near_top = np.array([(r['q_pid'][i], CH.pid.values[rank[i, 0]]) in nd for i in range(len(cq))])
print('  top-1 misses whose chunk text also sits in the right passage', int((m1 & same_txt).sum()),
      '| whose passage is a near-duplicate of the right one', int((m1 & near_top).sum()))
# Read the hits: 20 random misses at k = 5, read by one reader (question, the right passage,
# the top chunk) and tagged with one cause each. The script prints them for checking.
miss5 = np.where(~hit[:, :5].any(1))[0]
pick = np.random.default_rng(0).choice(miss5, 20, replace=False)
tags = ['wording', 'other passage', 'no entity', 'rare name', 'wording', 'rare name', 'no entity',
        'list or table', 'passing mention', 'no entity', 'wording', 'rare name', 'other passage',
        'other passage', 'passing mention', 'other passage', 'other passage', 'link-only instruction',
        'other passage', 'passing mention']
for i, tg in zip(pick, tags):
    print(f'   [{tg}] row {cq.index[i]}: {cq.instruction.iloc[i][:70]!r} | top chunk: {CH.text.values[rank[i, 0]][:60]!r}')
print('  tags of the 20 read misses', Counter(tags).most_common())

# Hybrid retrieval, current practice: BM25 on words, dense on meaning, fused by reciprocal
# rank (k = 60), then a cross-encoder reranks the fused top 20. Same questions, same chunks.
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
wtok = lambda t: re.findall(r'\w+', t.lower())
bm = BM25Okapi([wtok(t) for t in CH.text])
B_ = np.array([bm.get_scores(wtok(q)) for q in cq.instruction])
rank_b = np.argsort(-B_, axis=1)
rank_d = np.argsort(-S_, axis=1)
def rrf(*ranks, k=60, top=20):
    out = []
    for i in range(ranks[0].shape[0]):
        sc = {}
        for rk in ranks:
            for pos, j in enumerate(rk[i, :100]):
                sc[j] = sc.get(j, 0) + 1 / (k + pos + 1)
        out.append(sorted(sc, key=sc.get, reverse=True)[:top])
    return np.array(out)
rank_h = rrf(rank_b, rank_d)
ce = CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2', device='cpu', cache_folder=DATA + 'hf_cache')
RR = DATA + 'cache_ch04_rerank.npy'
if not os.path.exists(RR):
    pairs = [(q, CH.text.values[j]) for q, row in zip(cq.instruction, rank_h) for j in row]
    np.save(RR, ce.predict(pairs, batch_size=64, show_progress_bar=False).reshape(rank_h.shape))
rs = np.load(RR)
rank_r = np.take_along_axis(rank_h, np.argsort(-rs, axis=1), axis=1)
def recall(rk, k):
    return (r['chunk_pid'][rk[:, :k]] == r['q_pid'][:, None]).any(1)
for nm, rk in [('dense', rank_d), ('BM25', rank_b), ('hybrid RRF', rank_h), ('hybrid + rerank', rank_r)]:
    print(f'  {nm:16s} recall@1 {recall(rk, 1).mean():.4f} recall@5 {recall(rk, 5).mean():.4f}',
          '| misses at 1', int((~recall(rk, 1)).sum()), 'at 5', int((~recall(rk, 5)).sum()))
d5, h5 = recall(rank_d, 5), recall(rank_r, 5)
print('  dense misses at 5 fixed by hybrid + rerank', int((~d5 & h5).sum()), '| new misses', int((d5 & ~h5).sum()))
rare = [i for i, tg in zip(pick, tags) if tg == 'rare name']
print('  of the 3 read rare-name misses, found at 5 by hybrid + rerank', int(h5[rare].sum()))
print('  by tag, read misses found at 5 by hybrid + rerank', Counter(tg for i, tg in zip(pick, tags) if h5[i]).most_common())

# Figure 4.5: chunk lengths and recall at k
fig, (a1, a2) = new_fig(1, 2, h=4.2)
a1.hist(CH.tok, bins=np.arange(0, 136, 8), color=BLUE)
a1.axvline(np.median(CH.tok), color=ORANGE, lw=1.6)
a1.text(np.median(CH.tok) - 3, a1.get_ylim()[1] * 0.92, f'median {np.median(CH.tok):.0f}', ha='right',
        color=ORANGE, fontsize=9.5)
a1.set_xlabel('chunk length, cl100k tokens'); a1.set_ylabel('chunks')
ks_ = list(rec)
a2.plot(ks_, [rec[k] * 100 for k in ks_], marker='o', color=BLUE)
for k in (1, 5):
    a2.text(k + 0.3, rec[k] * 100 - 1.6, f'{rec[k]:.1%}', fontsize=9.5, color='#333', va='top')
a2.set_ylim(80, 100); a2.set_xticks(ks_)
a2.set_xlabel('k, chunks retrieved'); a2.set_ylabel('recall@k, % of questions')
finish(fig, (a1, a2), title='Questions find their passage, when written from it',
       subtitle=f'Dolly passages as a RAG corpus · {len(CH):,} chunks of up to 128 tokens · {len(cq):,} questions',
       path=IMG + 'ch04_fig_05.png')
print('figure 4.5 written')
