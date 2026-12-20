"""Chapter 3. Duplicates and near-duplicates.
Companion code for 'Inspecting LLM Data: What Did the Model Read?'. Recomputes every number in Chapter 3
and redraws Figures 3.1 to 3.5.
Data: databricks-dolly-15k (CC BY-SA 3.0) and C4 English validation shard 0
(allenai/c4, ODC-BY). Token counts use tiktoken cl100k_base throughout.
Expensive results are cached in data/cache_ch03_*; delete them to rebuild
(Dolly embeddings take about 5 minutes on two CPU cores, C4 MinHash about 1).
"""
import os
ROOT = os.environ.get('EDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import re
import hashlib
import unicodedata
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import tiktoken
from datasketch import MinHash, MinHashLSH

sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 20)
DATA = os.path.join(ROOT, 'data', '')
IMG = os.path.join(ROOT, 'images', '')
ENC = tiktoken.get_encoding('cl100k_base')


def norm(s):
    """Section 3.1: Unicode NFKC, lower case, drop punctuation, squeeze spaces."""
    s = unicodedata.normalize('NFKC', s).lower()
    s = re.sub(r'[^\w\s]', '', s)
    return re.sub(r'\s+', ' ', s).strip()


def shingles(t, k):
    w = t.split()
    return {' '.join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def exact_jaccard_pairs(texts, k):
    """All pairs with Jaccard > 0 on word k-shingles, by sparse products (fine for 15k short rows)."""
    S = [shingles(t, k) for t in texts]
    vocab, R, C = {}, [], []
    for i, s in enumerate(S):
        for x in s:
            C.append(vocab.setdefault(x, len(vocab))); R.append(i)
    X = sparse.csr_matrix((np.ones(len(R), dtype=np.float32), (R, C)), shape=(len(S), len(vocab)))
    sz = np.asarray(X.sum(1)).ravel()
    I = (X @ X.T).tocoo()
    m = I.row < I.col
    r, c, inter = I.row[m], I.col[m], I.data[m]
    return r, c, inter / (sz[r] + sz[c] - inter), S


def removable(i, j, n):
    """Rows that clustering (connected components) would drop, keeping the first row of each cluster."""
    A = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    return pd.Series(range(n)).groupby(lab).transform('min').values != np.arange(n)


# ================================================================ Dolly
d = pd.read_json(DATA + 'dolly.jsonl', lines=True)
n = len(d)
ni, nc, nr = [d[c].map(norm) for c in ['instruction', 'context', 'response']]
print('Dolly rows', n)
d['tok'] = [len(a) + len(b) + len(c) for a, b, c in zip(
    *(ENC.encode_ordinary_batch(d[c].tolist()) for c in ['instruction', 'context', 'response']))]
print('Dolly tokens (cl100k, instruction+context+response)', int(d.tok.sum()))

# ---------------------------------------------------------------- 3.1 exact duplicates
print('\n3.1 exact duplicates (extra copies beyond the first)')
print('  instruction raw', d.instruction.duplicated().sum(), '| normalized', ni.duplicated().sum())
print('  response raw', d.response.duplicated().sum(), '| normalized', nr.duplicated().sum(),
      '| groups', nr[nr.duplicated(keep=False)].nunique())
print('  prompt (instruction+context) normalized', pd.concat([ni, nc], axis=1).duplicated().sum())
lc = d[d.context.str.match(r'^[a-z]')]
print('  contexts starting lower case (section 2.6)', len(lc), '| of them exact full-row duplicates',
      int(lc[['instruction', 'context', 'response']].duplicated(keep=False).sum()))
print('  full row raw', d[['instruction', 'context', 'response']].duplicated().sum(),
      '| normalized', pd.concat([ni, nc, nr], axis=1).duplicated().sum())

# ---------------------------------------------------------------- 3.2 duplicates that disagree
g = d.assign(ni=ni, nc=nc, nr=nr)[ni.duplicated(keep=False)].groupby('ni')
print('\n3.2 normalized-instruction groups', g.ngroups, '| rows in them', int(g.size().sum()),
      '| sizes', g.size().value_counts().sort_index().to_dict())
print('  groups with more than one distinct response', int((g.nr.nunique() > 1).sum()))
print('  groups with more than one distinct context', int((g.nc.nunique() > 1).sum()))
print('  groups spanning more than one category', int((g.category.nunique() > 1).sum()))
print('  largest group', int(g.size().max()), '| distinct passages in it',
      int(g.nc.nunique()[g.size().idxmax()]))
sky = d[ni == 'why is the sky blue']
print('  "why is the sky blue": rows', len(sky), '| distinct normalized answers', sky.response.map(norm).nunique())
gp = d.assign(p=ni + ' || ' + nc, nr=nr)
gp = gp[gp.p.duplicated(keep=False)].groupby('p')
print('  prompt groups', gp.ngroups, '| with differing responses', int((gp.nr.nunique() > 1).sum()),
      '| spanning categories', int((gp.category.nunique() > 1).sum()))

# ---------------------------------------------------------------- 3.3 MinHash on prompts
print('\n3.3 near-duplicate prompts (instruction + context), exact Jaccard on word shingles')
P = (ni + ' ' + nc).str.strip()
fig1 = {}
for k in [1, 3, 5]:
    r, c, J, S = exact_jaccard_pairs(P, k)
    ths = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    fig1[k] = [removable(r[J >= t - 1e-9], c[J >= t - 1e-9], n).sum() for t in ths]
    print(f'  k={k}: removable rows by threshold', dict(zip(ths, fig1[k])),
          '| pairs >= 0.7', int((J >= 0.7).sum()))
    if k in (1, 5):
        for th in [0.5, 0.7, 0.9]:
            lsh = MinHashLSH(threshold=th, num_perm=128)
            mh = []
            for i, s in enumerate(S):
                h = MinHash(num_perm=128, seed=1)
                h.update_batch([x.encode() for x in s]); mh.append(h); lsh.insert(i, h)
            cand = {(i, j) for i, h in enumerate(mh) for j in lsh.query(h) if j > i}
            truth = set(zip(r[J >= th], c[J >= th]))
            tp = len(cand & truth)
            print(f'    LSH k={k} th={th} (b={lsh.b}, r={lsh.r}): candidates {len(cand)}, true pairs {len(truth)},'
                  f' recall {tp / len(truth):.3f}, precision {tp / len(cand):.3f}')
for s_ in [0.6, 0.7, 0.75, 0.8, 0.85]:
    print(f'  Lee et al. setting r=20, b=450 at s={s_}: {1 - (1 - s_ ** 20) ** 450:.3f}', end=';')
print()

# ---------------------------------------------------------------- 3.4 what the near-duplicates are
print('\n3.4 full row (instruction+context+response), k=5')
r, c, J, _ = exact_jaccard_pairs((ni + ' ' + nc + ' ' + nr).str.strip(), 5)
s8 = J >= 0.8
same_ctx = (nc.values[r] == nc.values[c]) & (nc.values[r] != '')
same_i = ni.values[r] == ni.values[c]
print('  pairs >= 0.8', int(s8.sum()), '| same non-empty context, different instruction',
      int((s8 & same_ctx & ~same_i).sum()), f'({(s8 & same_ctx & ~same_i).sum() / s8.sum():.1%})',
      '| removable', int(removable(r[s8], c[s8], n).sum()))
_hs = d.instruction.str.contains('who is the founder of House', regex=False).values
_S = [shingles(t, 5) for t in (ni + ' ' + nc).str.strip()[_hs]]
_J = [len(a & b) / len(a | b) for x, a in enumerate(_S) for b in _S[x + 1:]]
print('  template family "who is the founder of House ...":', int(_hs.sum()), 'rows, median prompt Jaccard (k=5)', round(float(np.median(_J)), 3))
vcx = d.context[d.context != ''].value_counts()
print('  context passages used by more than one row', int((vcx > 1).sum()), '| rows', int(vcx[vcx > 1].sum()),
      '| most rows for one passage', int(vcx.max()), '| distinct instructions on it',
      ni[d.context == vcx.index[0]].nunique())
print('  rows asking "who is the founder of House ..."',
      int(d.instruction.str.contains('founder of House', case=False).sum()))
r2, c2, J2, _ = exact_jaccard_pairs((ni + ' ' + nr).str.strip(), 5)
for th in [0.5, 0.7, 0.8, 0.9]:
    m = J2 >= th
    print(f'  instruction+response k=5 threshold {th}: pairs {m.sum()}, removable {removable(r2[m], c2[m], n).sum()}')

# ---------------------------------------------------------------- 3.5 semantic near-duplicates
EMB = DATA + 'cache_ch03_dolly_instr_emb.npy'
PAIRS = DATA + 'cache_ch03_dolly_pairs08.parquet'
if not os.path.exists(EMB):
    from sentence_transformers import SentenceTransformer
    mdl = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu',
                              cache_folder=DATA + 'hf_cache')
    E = mdl.encode(d.instruction.tolist(), batch_size=128, normalize_embeddings=True,
                   show_progress_bar=False).astype(np.float32)
    np.save(EMB, E)
E = np.load(EMB)
if not os.path.exists(PAIRS):
    I_, J_, V_ = [], [], []
    for s in range(0, len(E), 1000):
        B = E[s:s + 1000] @ E.T
        rr, cc = np.where(B >= 0.8)
        rr = rr + s; k_ = rr < cc
        I_ += list(rr[k_]); J_ += list(cc[k_]); V_ += list(B[rr[k_] - s, cc[k_]])
    pd.DataFrame({'i': I_, 'j': J_, 'cos': V_}).to_parquet(PAIRS)
pp = pd.read_parquet(PAIRS)
I_, J_, v = pp.i.values, pp.j.values, pp.cos.values
best = np.full(n, -1.0)
for s in range(0, n, 2000):
    B = E[s:s + 2000] @ E.T
    B[np.arange(B.shape[0]), np.arange(s, s + B.shape[0])] = -1
    best[s:s + 2000] = B.max(1)
print('\n3.5 instruction embeddings', E.shape, '| median nearest-neighbor cosine', round(float(np.median(best)), 3))
for t in [0.95, 0.9, 0.85]:
    print(f'  rows with a neighbor at cosine >= {t}:', int((best >= t - 1e-6).sum()))
# Hand-read labels for 20 random non-identical pairs per band: 1 = same question
# (the same answer would serve both), 0 = different question. The script prints the
# pairs so the reading can be checked.
labels = {(0.95, 1.01): [1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1],
          (0.90, 0.95): [0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1],
          (0.85, 0.90): [0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0]}
rng = np.random.default_rng(0)
band_rows = []
for (lo, hi), lab in labels.items():
    inb = (v >= lo) & (v < hi)
    m = np.where(inb & (ni.values[I_] != ni.values[J_]))[0]
    pick = rng.choice(m, 20, replace=False)
    print(f'  band {lo} to {hi}: pairs {inb.sum()}, non-identical {len(m)}, judged same question {sum(lab)} of 20')
    for k_, l_ in zip(pick, lab):
        print(f'     {l_} {v[k_]:.3f} {d.instruction[I_[k_]][:70]!r} || {d.instruction[J_[k_]][:70]!r}')
    band_rows.append((f'{lo:.2f} to {min(hi, 1):.2f}', inb.sum(), len(m), sum(lab)))
oy = d.instruction.str.contains('coast oyster', case=False)
print('  example pair: rows asking about east or west coast oysters', int(oy.sum()))

# ---------------------------------------------------------------- 3.7 what dedup changes (Dolly)
pol = {}
pol['Exact full row'] = pd.concat([ni, nc, nr], axis=1).duplicated().values
pol['Exact prompt'] = pd.concat([ni, nc], axis=1).duplicated().values
m = (J >= 0.8)
pol['MinHash full row, J >= 0.8'] = removable(r[m], c[m], n)
m = J2 >= 0.8
pol['MinHash instruction+response, J >= 0.8'] = removable(r2[m], c2[m], n)
q = pp[(pp.cos >= 0.95) & (nc.values[pp.i] == nc.values[pp.j])]
pol['Embedding, cosine >= 0.95, same context'] = removable(q.i.values, q.j.values, n)
pol['Automatic: exact prompt + MinHash instr+resp'] = pol['Exact prompt'] | pol['MinHash instruction+response, J >= 0.8']
pol['Automatic + embedding pairs'] = pol['Automatic: exact prompt + MinHash instr+resp'] | pol['Embedding, cosine >= 0.95, same context']
base = d.category.value_counts(normalize=True)
print('\n3.7 dedup policies on Dolly')
for k_, m in pol.items():
    after = d.category[~m].value_counts(normalize=True)
    print(f'  {k_}: rows {m.sum()} ({m.mean():.2%}), tokens {d.tok[m].sum()} ({d.tok[m].sum() / d.tok.sum():.2%}),'
          f' largest change in a category share {((after - base) * 100).abs().max():.2f} points')
auto = pol['Automatic: exact prompt + MinHash instr+resp']
full = pol['Automatic + embedding pairs']
cat = pd.DataFrame({'rows': d.category.value_counts(),
                    'auto_removed_pct': (d.category[auto].value_counts() / d.category.value_counts() * 100).round(2),
                    'with_emb_removed_pct': (d.category[full].value_counts() / d.category.value_counts() * 100).round(2)}).fillna(0)
cat['share_before'] = (d.category.value_counts(normalize=True) * 100).round(2)
cat['share_after_full'] = (d.category[~full].value_counts(normalize=True) * 100).round(2)
print(cat.sort_values('with_emb_removed_pct', ascending=False))

# ================================================================ C4 shard
c4 = pd.read_json(DATA + 'c4_val_00.json.gz', lines=True)
N = len(c4)
c4['dom'] = c4.url.str.extract(r'https?://([^/]+)')[0].str.lower().str.removeprefix('www.')
c4['tok'] = [len(x) for x in ENC.encode_ordinary_batch(c4.text.tolist())]
print('\n3.6 C4 shard documents', N, '| tokens (cl100k)', int(c4.tok.sum()))
print('  exact duplicate documents raw', c4.text.duplicated().sum(), '| normalized', c4.text.map(norm).duplicated().sum(),
      '| duplicate URLs', c4.url.duplicated().sum())
lines = pd.Series([x.strip() for t in c4.text for x in t.split('\n')])
print('  lines', len(lines), '| distinct', lines.nunique(), '| lines repeated anywhere', int(lines.duplicated().sum()))

# shared word 13-grams across documents (stable 8-byte hashes)
H, D_ = [], []
for i, t in enumerate(c4.text):
    w = norm(t).split()
    h = {hashlib.blake2b(' '.join(w[j:j + 13]).encode(), digest_size=8).digest() for j in range(len(w) - 12)}
    H.extend(h); D_.extend([i] * len(h))
H = np.frombuffer(b''.join(H), dtype=np.uint64); D_ = np.array(D_, dtype=np.int32)
u, inv, cnt = np.unique(H, return_inverse=True, return_counts=True)
shared = cnt[inv] >= 2
docs_sh = np.unique(D_[shared])
per = pd.Series(shared).groupby(D_).mean()
print('  word 13-grams', len(H), '| in two or more documents', int(shared.sum()), f'({shared.mean():.2%})',
      '| documents with at least one', len(docs_sh), f'({len(docs_sh) / N:.1%})',
      '| documents with over half of theirs shared', int((per > 0.5).sum()), '| most documents for one 13-gram', int(cnt.max()))

# MinHash on documents, 5-word shingles, 128 permutations
SIG = DATA + 'cache_ch03_c4_minhash.npy'
if not os.path.exists(SIG):
    sig = np.zeros((N, 128), dtype=np.uint64)
    for i, t in enumerate(c4.text):
        m_ = MinHash(num_perm=128, seed=1)
        m_.update_batch([s.encode() for s in shingles(norm(t), 5)]); sig[i] = m_.hashvalues
    np.save(SIG, sig)
sig = np.load(SIG)
CP = DATA + 'cache_ch03_c4_pairs.parquet'
if not os.path.exists(CP):
    mh = [MinHash(num_perm=128, seed=1, hashvalues=sig[i], scheme='affine32') for i in range(N)]
    lsh = MinHashLSH(threshold=0.5, num_perm=128)
    for i, m_ in enumerate(mh):
        lsh.insert(i, m_)
    cand = {(i, j) for i, m_ in enumerate(mh) for j in lsh.query(m_) if j > i}
    rows = []
    for i, j in cand:
        A, B = shingles(norm(c4.text[i]), 5), shingles(norm(c4.text[j]), 5)
        rows.append((i, j, len(A & B) / len(A | B), mh[i].jaccard(mh[j])))
    pd.DataFrame(rows, columns=['i', 'j', 'J', 'Jest']).to_parquet(CP)
cp = pd.read_parquet(CP)
print('  LSH candidates at 0.5', len(cp), '| mean |estimate - exact|', round((cp.J - cp.Jest).abs().mean(), 3))
c4_rows = []
for th in [0.5, 0.7, 0.8, 0.9]:
    s = cp[cp.J >= th]
    rem = removable(s.i.values, s.j.values, N)
    A = sparse.coo_matrix((np.ones(len(s)), (s.i, s.j)), shape=(N, N))
    _, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab); inc = sizes[lab] > 1
    same = (c4.dom.values[s.i] == c4.dom.values[s.j]).mean()
    print(f'  threshold {th}: pairs {len(s)}, documents in clusters {inc.sum()}, clusters {(sizes > 1).sum()},'
          f' largest {sizes.max()}, removable {rem.sum()} ({rem.mean():.2%}), tokens {c4.tok[rem].sum()}'
          f' ({c4.tok[rem].sum() / c4.tok.sum():.2%}), same-domain pairs {same:.1%}, domains {c4.dom[inc].nunique()}')
    c4_rows.append((th, len(s), inc.sum(), rem.sum(), same))
# A wider search (LSH threshold 0.3) to see what the 0.5 setting missed
CW = DATA + 'cache_ch03_c4_pairs_wide.parquet'
if not os.path.exists(CW):
    mh = [MinHash(num_perm=128, seed=1, hashvalues=sig[i], scheme='affine32') for i in range(N)]
    lsh = MinHashLSH(threshold=0.3, num_perm=128)
    for i, m_ in enumerate(mh):
        lsh.insert(i, m_)
    seen = set(zip(cp.i, cp.j))
    wide = {(i, j) for i, m_ in enumerate(mh) for j in lsh.query(m_) if j > i} - seen
    rows = []
    for i, j in wide:
        A, B = shingles(norm(c4.text[i]), 5), shingles(norm(c4.text[j]), 5)
        rows.append((i, j, len(A & B) / len(A | B)))
    pd.DataFrame(rows, columns=['i', 'j', 'J']).to_parquet(CW)
cw = pd.read_parquet(CW)
print('  wider LSH (threshold 0.3): further candidate pairs', len(cw), '| of them with exact Jaccard >= 0.5:',
      int((cw.J >= 0.5).sum()), '| >= 0.7:', int((cw.J >= 0.7).sum()))
# rows the embedding rule adds to the automatic policy, and the pairs a reviewer would read
print('  3.7 embedding rule: pairs at cosine >= 0.95 with the same context', len(q), '| exact prompt copies',
      int((ni.values[q.i] == ni.values[q.j]).sum()), '| not exact copies',
      int((ni.values[q.i] != ni.values[q.j]).sum()), '| rows added to the automatic policy',
      int((full & ~auto).sum()), '| rows the rule removes on its own', int(pol['Embedding, cosine >= 0.95, same context'].sum()))
s7 = cp[cp.J >= 0.7]
tmpl = pd.concat([c4.url[s7.i], c4.url[s7.j]]).drop_duplicates()
print('  documents in pairs >= 0.7 whose URL path holds "-in-" (place-name template pages)',
      int(tmpl.str.contains(r'/[^/]*-in-[^/]*/?$').sum()), 'of', len(tmpl))

# ================================================================ figures
apply()
# Figure 3.1: shingle size and threshold on Dolly prompts
fig, ax = new_fig()
ths = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
for k, col in zip([1, 3, 5], [ORANGE, GREEN, BLUE]):
    ax.plot(ths, fig1[k], marker='o', color=col)
    off = {1: (0.515, fig1[1][0], 'center'), 3: (0.52, fig1[3][0] + 120, 'bottom'), 5: (0.72, 430, 'top')}[k]
    ax.text(off[0], off[1], f'{k}-word shingles', color=col, fontsize=10, va=off[2],
            ha='left', fontweight='bold')
ax.set_xlabel('Jaccard threshold (exact, on word shingles)')
ax.set_ylabel('Rows a dedup would drop')
ax.set_xticks(ths)
ax.set_ylim(0, max(fig1[1]) * 1.12)
finish(fig, ax, title='Single words call most short prompts duplicates',
       subtitle='Dolly prompts (instruction + context): rows dropped by threshold and shingle size',
       path=IMG + 'ch03_fig_01.png')

# Figure 3.2: semantic bands
fig, ax = new_fig()
names = [b[0] for b in band_rows]
same = [b[3] for b in band_rows]
names = [f'{b[0]}\n({b[2]} pairs)' for b in band_rows]
ax.barh(names, [20] * 3, color='#e9e9e4')
ax.barh(names, same, color=BLUE)
for y, (nm, pairs, nonid, sm) in enumerate(band_rows):
    ax.text(sm - 0.4, y, f'{sm} of 20 same question', va='center', ha='right', fontsize=10, color='white')
ax.set_xlim(0, 20); ax.set_xticks([0, 5, 10, 15, 20])
ax.invert_yaxis(); ax.grid(axis='y', visible=False)
ax.set_xlabel('Random non-identical pairs read by hand (of 20 per band)')
ax.set_ylabel('Cosine similarity band')
finish(fig, ax, title='Below 0.90 cosine, most neighbors ask something else',
       subtitle='Dolly instructions, all-MiniLM-L6-v2 embeddings: hand-read sample per band',
       path=IMG + 'ch03_fig_02.png')

# Figure 3.3: C4 candidate pairs by exact Jaccard, same vs different domain
fig, ax = new_fig()
bins = np.arange(0.1, 1.0001, 0.05)
sd = c4.dom.values[cp.i] == c4.dom.values[cp.j]
ax.hist(cp.J[~sd], bins=bins, histtype='step', lw=2.4, color=ORANGE, label='Different domains')
ax.hist(cp.J[sd], bins=bins, histtype='step', lw=2.4, color=BLUE, label='Same domain')
ax.axvline(0.8, color=GREY, lw=1.2, ls='--')
ax.text(0.81, ax.get_ylim()[1] * 0.92, '0.8, the threshold\nof Lee et al.', fontsize=9.5, color=GREY, va='top')
ax.legend(loc='upper left')
ax.set_xlabel('Exact Jaccard similarity (5-word shingles)')
ax.set_ylabel('Candidate pairs from LSH')
finish(fig, ax, title='The closest copies come from one site each',
       subtitle=f'C4 validation shard 0, {len(cp)} LSH candidate pairs (threshold 0.5, 128 permutations)',
       path=IMG + 'ch03_fig_03.png')

# Figure 3.4: what dedup removes by category
fig, ax = new_fig()
cs = cat.sort_values('with_emb_removed_pct')
y = np.arange(len(cs))
ax.barh(y + 0.2, cs.auto_removed_pct, height=0.4, color=BLUE, label='Exact prompt + MinHash')
ax.barh(y - 0.2, cs.with_emb_removed_pct, height=0.4, color=ORANGE, label='Plus embedding pairs')
ax.set_yticks(y); ax.set_yticklabels(cs.index)
ax.grid(axis='y', visible=False)
ax.set_xlabel('Rows removed, % of the category')
ax.legend(loc='lower right')
finish(fig, ax, title='Dedup lands hardest on general questions',
       subtitle='Dolly, rows removed by two dedup policies, as a share of each category',
       path=IMG + 'ch03_fig_04.png')


# Figure 3.5: decision tree
def draw_tree(questions, right_words, leaves, last_leaf, path, title, subtitle, hi=None):
    apply()
    fig, ax = new_fig(h=5.6)
    ax.axis('off'); ax.grid(False); ax.set_xlim(0, 100)
    n_ = len(questions); qx, qw, qh, lx, lw = 1, 41, 13, 56, 43
    ys = [86 - i * 21 for i in range(n_)]

    def box(x, y, w, t, fc, tc, ec='none'):
        ax.add_patch(FancyBboxPatch((x, y - qh / 2), w, qh, boxstyle='round,pad=0.3,rounding_size=1.2',
                                    fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y, t, ha='center', va='center', color=tc, fontsize=9.3, linespacing=1.25)

    def arrow(a, b, **kw):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=12, color=GREY, lw=1.3, **kw))
    other = {'yes': 'no', 'no': 'yes'}
    for i, (q_, word, leaf) in enumerate(zip(questions, right_words, leaves)):
        y = ys[i]
        box(qx, y, qw, q_, 'white', '#1b1b1b', ec=BLUE)
        box(lx, y, lw, leaf, ORANGE if hi == i else BLUE, 'white')
        arrow((qx + qw + 0.8, y), (lx - 0.8, y))
        ax.text((qx + qw + lx) / 2, y + 1.6, word, ha='center', va='bottom', fontsize=9, color=GREY)
        if i < n_ - 1:
            arrow((qx + qw / 2, y - qh / 2 - 0.8), (qx + qw / 2, ys[i + 1] + qh / 2 + 0.8))
            ax.text(qx + qw / 2 + 1.2, (y + ys[i + 1]) / 2, other[word], fontsize=9, color=GREY, va='center')
    y = ys[-1] - 21
    arrow((qx + qw / 2, ys[-1] - qh / 2 - 0.8), (lx - 0.8, y), connectionstyle='angle,angleA=-90,angleB=180,rad=0')
    ax.text(qx + qw / 2 + 1.2, y + 4, other[right_words[-1]], fontsize=9, color=GREY)
    box(lx, y, lw, last_leaf, ORANGE if hi == n_ else BLUE, 'white')
    ax.set_ylim(y - 9, 96)
    finish(fig, ax, title=title, subtitle=subtitle, path=path)


draw_tree(['Whole record identical after\nnormalizing case and punctuation?',
           'Same prompt, but answers\nor labels disagree?',
           'MinHash Jaccard 0.8 or more\non the unit you train on?',
           'Embedding neighbor at 0.95,\nsame context?'],
          ['yes', 'yes', 'yes', 'yes'],
          ['Keep one copy; log the\nrest with counts (3.1)',
           'Keep one row per group, log the\nrest; review mixed labels (3.2)',
           'Drop to one per cluster;\ncheck a sample first (3.3, 3.4)',
           'Queue for review, do not\ndrop automatically (3.5)'],
          'Keep; record rows and tokens\nremoved, category by category (3.7)',
          IMG + 'ch03_fig_05.png', 'Decide the unit, then the threshold',
          'Duplicates in an instruction set or a corpus shard · leaves name the section', hi=3)

