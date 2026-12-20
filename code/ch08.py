"""Chapter 8. Model outputs, and the decision.
Companion code for 'Inspecting LLM Data: What Did the Model Read?'. Recomputes every MT-Bench number
in Chapter 8 and redraws Figures 8.1 to 8.4. Data: lmsys/mt_bench_human_judgments
(CC BY 4.0), splits human and gpt4_pair, saved as mtb_human.parquet and
mtb_gpt4_pair.parquet. Also recomputes the Dolly numbers used in the gate trail
(section 8.8). Token counts use tiktoken cl100k_base throughout."""
import os
ROOT = os.environ.get('LLMEDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import itertools
import numpy as np
import pandas as pd
import tiktoken
import statsmodels.api as sm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN

DATA = os.path.join(ROOT, 'data', '')
IMG = os.path.join(ROOT, 'images', '')
enc = tiktoken.get_encoding('cl100k_base')

# MT-Bench question ids 81 to 160, ten per category, in this order
# (category field of question.jsonl in the FastChat repository, llm_judge/data/mt_bench).
CAT = ['writing', 'roleplay', 'reasoning', 'math', 'coding', 'extraction', 'stem', 'humanities']

# ---------------------------------------------------------------- 8.1 load and audit
h = pd.read_parquet(DATA + 'mtb_human.parquet')
g = pd.read_parquet(DATA + 'mtb_gpt4_pair.parquet')
print('human', h.shape, '| gpt4_pair', g.shape)
print('columns', list(h.columns))
print('human winner', h.winner.value_counts().to_dict())
print('gpt4 winner', g.winner.value_counts().to_dict())
print('judges', h.judge.nunique(), '| experts', h.judge.str.startswith('expert').groupby(h.judge).first().sum(),
      '| authors', h[h.judge.str.startswith('author')].judge.nunique())
print('expert rows', h.judge.str.startswith('expert').sum(), '| author rows', h.judge.str.startswith('author').sum())
print('questions', h.question_id.nunique(), h.question_id.min(), 'to', h.question_id.max(),
      '| turns', h.turn.value_counts().sort_index().to_dict())
print('messages per conversation', h.conversation_a.map(len).value_counts().to_dict(),
      '| roles', [m['role'] for m in h.conversation_a.iloc[0]])
same_q = all((a[0]['content'] == b[0]['content']) and (a[2]['content'] == b[2]['content'])
             for a, b in zip(h.conversation_a, h.conversation_b))
print('user turns identical in a and b:', same_q)
print('models', sorted(set(h.model_a) | set(h.model_b)))


def prep(d):
    d = d.copy()
    d['cat'] = [CAT[(q - 81) // 10] for q in d.question_id]
    d['m1'] = np.where(d.model_a < d.model_b, d.model_a, d.model_b)
    d['m2'] = np.where(d.model_a < d.model_b, d.model_b, d.model_a)
    d['w'] = np.where(d.winner == 'model_a', d.model_a,
                      np.where(d.winner == 'model_b', d.model_b, 'tie'))
    d['la'] = [len(enc.encode(c[2 * t - 1]['content'])) for c, t in zip(d.conversation_a, d.turn)]
    d['lb'] = [len(enc.encode(c[2 * t - 1]['content'])) for c, t in zip(d.conversation_b, d.turn)]
    return d


h, g = prep(h), prep(g)
K = ['question_id', 'm1', 'm2', 'turn']
M = sorted(set(h.m1) | set(h.m2))
keys = h.groupby(K).size()
print('human: distinct items (question, pair, turn)', len(keys), '| votes per item',
      keys.value_counts().sort_index().to_dict())
print('gpt4: items', g.groupby(K).ngroups, '| ordered pairs', g.groupby(['model_a', 'model_b']).ngroups)
dup = h[h.duplicated(K + ['judge'], keep=False)]
print('same judge twice on one item:', len(dup) // 2, dup[K + ['judge', 'winner']].to_dict('records'))
print('human tie share', round((h.w == 'tie').mean(), 4),
      '| gpt4 tie', (g.winner == 'tie').sum(), '| gpt4 inconsistent', (g.winner == 'tie (inconsistent)').sum(),
      round((g.winner == 'tie (inconsistent)').mean(), 4))

# response lengths: one row per model, question and turn
L = pd.concat([g[['model_a', 'question_id', 'turn', 'la']].set_axis(['m', 'q', 't', 'l'], axis=1),
               g[['model_b', 'question_id', 'turn', 'lb']].set_axis(['m', 'q', 't', 'l'], axis=1)])
L = L.drop_duplicates(['m', 'q', 't'])
print('responses', len(L), '| empty responses', (L.l == 0).sum(), L[L.l == 0].to_dict('records'))
lead = L.merge(pd.concat([g[['model_a', 'question_id', 'turn', 'conversation_a']].set_axis(['m', 'q', 't', 'c'], axis=1),
                          g[['model_b', 'question_id', 'turn', 'conversation_b']].set_axis(['m', 'q', 't', 'c'], axis=1)])
               .drop_duplicates(['m', 'q', 't']), on=['m', 'q', 't'])
role = lead.apply(lambda r: r.c[2 * r.t - 1]['content'], axis=1).str.contains(r'(?:^|\n)\s*(?:###\s*)?(?:Human|User|Assistant)\s*:')
print('answers with an invented role turn:', role.sum(), lead[role][['m', 'q', 't']].to_dict('records'))
print('median tokens per response (cl100k_base):', L.groupby('m').l.median().to_dict())
print('max tokens per response:', L.groupby('m').l.max().to_dict())

# ---------------------------------------------------------------- 8.2 agreement
def agree(x, a='w', b='gw'):
    y = x[(x[a] != 'tie') & (x[b] != 'tie')]
    return (x[a] == x[b]).mean(), len(x), (y[a] == y[b]).mean(), len(y)


m = h.merge(g[K + ['w']].rename(columns={'w': 'gw'}), on=K)
ex = m[m.judge.str.startswith('expert')]
print('human votes matched to a GPT-4 verdict', len(m))
for t in [1, 2]:
    print(f'turn {t} GPT-4 vs experts  with ties %.3f (n=%d)  without ties %.3f (n=%d)' % agree(ex[ex.turn == t]))
print('both turns GPT-4 vs experts  %.3f (n=%d)  %.3f (n=%d)' % agree(ex))
print('both turns GPT-4 vs all 65 judges %.3f (n=%d)  %.3f (n=%d)' % agree(m))

rows = []
e = h[h.judge.str.startswith('expert')]
for k, grp in e.groupby(K):
    for (j1, w1), (j2, w2) in itertools.combinations(list(zip(grp.judge, grp.w)), 2):
        if j1 != j2:
            rows.append((k[3], w1, w2, k[0]))
hh = pd.DataFrame(rows, columns=['turn', 'w', 'gw', 'question_id'])
hh['cat'] = hh.question_id.sub(81).floordiv(10).map(dict(enumerate(CAT)))
for t in [1, 2]:
    print(f'turn {t} expert vs expert   with ties %.3f (n=%d)  without ties %.3f (n=%d)' % agree(hh[hh.turn == t]))
print('both turns expert vs expert %.3f (n=%d)  %.3f (n=%d)' % agree(hh))

# chance agreement without ties: two coin flips agree half the time
bycat = pd.DataFrame([(c,) + agree(m[m.cat == c]) for c in CAT],
                     columns=['cat', 'S1', 'n1', 'S2', 'n2']).set_index('cat')
print('GPT-4 vs all human votes, by category:'); print(bycat.round(3).sort_values('S2'))
# the same slices for experts only, beside the expert-expert baseline of each slice
excat = pd.DataFrame([(c,) + agree(ex[ex.cat == c])[2:] + agree(hh[hh.cat == c])[2:] for c in CAT],
                     columns=['cat', 'g4_expert', 'n', 'expert_expert', 'n_pairs']).set_index('cat')
print('ties out, by category: GPT-4 vs expert, and expert vs expert'); print(excat.round(3).sort_values('g4_expert'))
vq = h.groupby('question_id').size()
print('human votes per question: min', vq.min(), 'median', vq.median(), 'max', vq.max())
print('human tie share by category', h.groupby('cat').w.apply(lambda s: (s == 'tie').mean()).round(3).to_dict())
print('by turn: %.3f %.3f | %.3f %.3f' % (agree(m[m.turn == 1])[0], agree(m[m.turn == 1])[2],
                                       agree(m[m.turn == 2])[0], agree(m[m.turn == 2])[2]))

# ---------------------------------------------------------------- 8.3 order (position)
dec_h = h.winner.isin(['model_a', 'model_b'])
print('human: model_a share of decisive votes', round((h.winner == 'model_a').sum() / dec_h.sum(), 4), dec_h.sum())
g['pair'] = [' vs '.join(p) for p in zip(g.m1, g.m2)]
inc = g.groupby('pair').winner.apply(lambda s: (s == 'tie (inconsistent)').mean()).sort_values()
print('GPT-4 inconsistent share by pair:'); print(inc.round(3))
print('inconsistent by turn', g.groupby('turn').winner.apply(lambda s: (s == 'tie (inconsistent)').mean()).round(3).to_dict())
print('inconsistent by category', g.groupby('cat').winner.apply(lambda s: (s == 'tie (inconsistent)').mean()).round(3).to_dict())
# closeness of the pair: gap in GPT-4 judge win rate between the two models
gw_rate = pd.concat([pd.DataFrame({'m': g.model_a, 's': np.where(g.w == g.model_a, 1.0, np.where(g.w == 'tie', .5, 0))}),
                     pd.DataFrame({'m': g.model_b, 's': np.where(g.w == g.model_b, 1.0, np.where(g.w == 'tie', .5, 0))})]).groupby('m').s.mean()
gap = pd.Series({p: abs(gw_rate[p.split(' vs ')[0]] - gw_rate[p.split(' vs ')[1]]) for p in inc.index})
print('Spearman r, pair gap vs inconsistent share', round(gap.corr(inc, method='spearman'), 3))

# ---------------------------------------------------------------- 8.4 length
strong = ['claude-v1', 'gpt-3.5-turbo', 'gpt-4', 'vicuna-13b-v1.2']
lenres = {}
for nm, d in [('human', h), ('gpt4', g)]:
    dec = d[d.winner.isin(['model_a', 'model_b']) & (d.la != d.lb)].copy()
    dec['y'] = (dec.winner == 'model_a').astype(int)
    lw = np.where(dec.y == 1, dec.la > dec.lb, dec.lb > dec.la)
    s = dec.model_a.isin(strong) & dec.model_b.isin(strong)
    X = pd.DataFrame({k: (dec.model_a == k).astype(int) - (dec.model_b == k).astype(int) for k in M[1:]}, index=dec.index)
    X['loglen'] = np.log2((dec.la + 1) / (dec.lb + 1))
    # votes on one question are not independent: standard errors clustered by question
    r = sm.Logit(dec.y, X).fit(disp=0, cov_type='cluster', cov_kwds={'groups': dec.question_id})
    ci = np.exp(r.conf_int().loc['loglen']).values
    ci0 = np.exp(sm.Logit(dec.y, X).fit(disp=0).conf_int().loc['loglen']).values
    print(f'{nm}: interval if votes were independent {ci0[0]:.2f} to {ci0[1]:.2f}')
    print(f'{nm}: decisive votes {len(dec)}, longer won {lw.mean():.3f}; among the four stronger models '
          f'{s.sum()} votes, longer won {lw[s.values].mean():.3f}; odds ratio per doubling of length, '
          f'model strength held fixed, {np.exp(r.params.loglen):.2f} ({ci[0]:.2f} to {ci[1]:.2f}, clustered by question)')
    ratio = np.maximum(dec.la, dec.lb) / np.minimum(dec.la, dec.lb).clip(lower=1)
    b = pd.cut(ratio[s], [1, 1.25, 1.5, 2, np.inf], right=False)
    tab = pd.Series(lw[s.values], index=dec.index[s.values]).groupby(b.values, observed=False).agg(['mean', 'size'])
    print(tab.round(3))
    lenres[nm] = tab

# ---------------------------------------------------------------- 8.4 length-controlled win rates
# The 8.4 regression (one strength term per model, log2 length ratio) predicts each verdict;
# setting the length term to zero gives a model's win chance against an opponent at equal length.
for nm, d in [('human', h), ('gpt4', g)]:
    dec = d[d.winner.isin(['model_a', 'model_b']) & (d.la != d.lb)].copy()
    dec['y'] = (dec.winner == 'model_a').astype(int)
    X = pd.DataFrame({k: (dec.model_a == k).astype(int) - (dec.model_b == k).astype(int) for k in M[1:]}, index=dec.index)
    X['loglen'] = np.log2((dec.la + 1) / (dec.lb + 1))
    th = sm.Logit(dec.y, X).fit(disp=0).params
    st_ = {M[0]: 0.0, **{k: th[k] for k in M[1:]}}
    sig = lambda z: 1 / (1 + np.exp(-z))
    rows = []
    for m_ in M:
        a_, b_ = dec[dec.model_a == m_], dec[dec.model_b == m_]
        raw = (a_.y.sum() + (1 - b_.y).sum()) / (len(a_) + len(b_))
        lc = np.mean([sig(st_[m_] - st_[o]) for o in list(a_.model_b) + list(b_.model_a)])
        rows.append((m_, len(a_) + len(b_), round(raw, 3), round(lc, 3)))
    print(f'8.4 length-controlled, {nm}: odds ratio per doubling {np.exp(th.loglen):.2f}')
    print(pd.DataFrame(rows, columns=['model', 'decisive', 'raw share', 'length-controlled']).to_string(index=False))
    pr = dec[dec.model_a.isin(['claude-v1', 'gpt-3.5-turbo']) & dec.model_b.isin(['claude-v1', 'gpt-3.5-turbo'])]
    cw = ((pr.model_a == 'claude-v1') & (pr.y == 1)) | ((pr.model_b == 'claude-v1') & (pr.y == 0))
    print(f'  claude-v1 against gpt-3.5-turbo: decisive {len(pr)}, raw {cw.mean():.3f}, '
          f'at equal length {sig(st_["claude-v1"] - st_["gpt-3.5-turbo"]):.3f}')

# ---------------------------------------------------------------- 8.4 a judge grading its own model (self-preference)
from scipy.stats import binomtest as _bt
dec = ex[(ex.w != 'tie') & (ex.gw != 'tie')]
print('8.4 self-preference: decisive expert votes matched to a decisive GPT-4 verdict', len(dec))
for mm in ['gpt-4', 'claude-v1', 'gpt-3.5-turbo', 'vicuna-13b-v1.2', 'alpaca-13b', 'llama-13b']:
    sm = dec[(dec.m1 == mm) | (dec.m2 == mm)]
    a_, b_ = int(((sm.gw == mm) & (sm.w != mm)).sum()), int(((sm.gw != mm) & (sm.w == mm)).sum())
    print(f'  {mm}: votes {len(sm)}, GPT-4 judge gives it the win {(sm.gw == mm).mean():.3f}, experts {(sm.w == mm).mean():.3f};',
          f'judge-only wins {a_}, expert-only wins {b_}, sign test p {_bt(a_, a_ + b_).pvalue:.2g}')
sg = dec[(dec.m1 == 'gpt-4') | (dec.m2 == 'gpt-4')]
lean = ((sg.gw == 'gpt-4') & (sg.w != 'gpt-4')).astype(int).groupby(sg.question_id).sum() - \
       ((sg.gw != 'gpt-4') & (sg.w == 'gpt-4')).astype(int).groupby(sg.question_id).sum()
nz = lean[lean != 0]
print(f'  gpt-4 votes on {sg[K].drop_duplicates().shape[0]} items, {sg.question_id.nunique()} questions;',
      f'questions leaning either way {len(nz)}, toward the judge {int((nz > 0).sum())},',
      f'sign test by question p {_bt(int((nz > 0).sum()), len(nz)).pvalue:.1g}')
for p1, p2 in [('gpt-3.5-turbo', 'gpt-4'), ('claude-v1', 'gpt-4'), ('claude-v1', 'gpt-3.5-turbo')]:
    sp = dec[(dec.m1 == p1) & (dec.m2 == p2)]
    print(f'  pair {p2} vs {p1}: votes {len(sp)}, judge picks {p2} {(sp.gw == p2).mean():.3f}, experts {(sp.w == p2).mean():.3f},',
          f'judge-only {int(((sp.gw == p2) & (sp.w != p2)).sum())}, expert-only {int(((sp.gw != p2) & (sp.w == p2)).sum())}')

# ---------------------------------------------------------------- 8.5 win rates and ranking
def long_scores(d):
    a = pd.DataFrame({'q': d.question_id, 'm': d.model_a, 's': np.where(d.w == d.model_a, 1.0, np.where(d.w == 'tie', .5, 0))})
    b = pd.DataFrame({'q': d.question_id, 'm': d.model_b, 's': np.where(d.w == d.model_b, 1.0, np.where(d.w == 'tie', .5, 0))})
    return pd.concat([a, b])


boot = {}
for nm, d in [('human', h), ('gpt4', g)]:
    Lg = long_scores(d)
    tab = Lg.groupby(['q', 'm']).s.agg(['sum', 'size']).unstack()
    qs = np.arange(81, 161)
    S, N = tab['sum'].reindex(qs).fillna(0).values, tab['size'].reindex(qs).fillna(0).values
    wr = S.sum(0) / N.sum(0)
    rng = np.random.default_rng(0)
    B = np.array([(S[i].sum(0) / N[i].sum(0)) for i in (rng.integers(0, 80, 80) for _ in range(2000))])
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    if nm == 'human':
        _rv = np.random.default_rng(0)
        _lg = Lg[Lg.m == 'claude-v1'].s.values
        _bv = np.array([_lg[_rv.integers(0, len(_lg), len(_lg))].mean() for _ in range(2000)])
        _j = list(tab['sum'].columns).index('claude-v1')
        print('  claude-v1 interval width, bootstrap over votes', round(float(np.diff(np.percentile(_bv, [2.5, 97.5]))[0]) * 100, 1),
              'points | bootstrap over questions', round(float(hi[_j] - lo[_j]) * 100, 1), 'points')
    ranks = (-B).argsort(1).argsort(1) + 1
    out = pd.DataFrame({'win_rate': wr, 'lo': lo, 'hi': hi, 'n': N.sum(0).astype(int),
                        'top_share': (ranks == 1).mean(0),
                        'ranks_seen': [f'{ranks[:, j].min()} to {ranks[:, j].max()}' for j in range(len(M))]},
                       index=tab['sum'].columns).sort_values('win_rate', ascending=False)
    print(nm, 'win rates (ties count half), 95% bootstrap over the 80 questions, 2,000 resamples, seed 0')
    print(out.round(3))
    order = np.argsort(-wr)
    print(nm, 'share of resamples with the full order unchanged', round((np.argsort(-B, 1) == order).all(1).mean(), 4))
    srt = out.index.tolist(); col = list(tab['sum'].columns)
    for a, b in zip(srt, srt[1:]):
        print(f'   {a} above {b} in {(B[:, col.index(a)] > B[:, col.index(b)]).mean():.3f} of resamples')
    boot[nm] = out

# like with like: GPT-4 verdicts on exactly the items and vote counts the humans judged
mm = m.copy(); mm['w'] = mm['gw']
like = long_scores(mm).groupby('m').s.mean()
print('GPT-4 judge win rates on the human-judged items, one per human vote:', like.round(3).to_dict())
for nm, d in [('human', h), ('gpt4', g)]:
    Lg = long_scores(d); Lg['cat'] = [CAT[(q - 81) // 10] for q in Lg.q]
    print(nm, 'gpt-4 win rate by category', Lg[Lg.m == 'gpt-4'].groupby('cat').s.mean().round(3).to_dict())

# ---------------------------------------------------------------- 8.7 the answers as an output log
from statsmodels.stats.proportion import proportion_confint


def wilson(k, n):
    lo_, hi_ = proportion_confint(k, n, method='wilson')
    return f'{k} of {n} ({lo_:.0%} to {hi_:.0%}, 95% Wilson)'


rows_ = []
for s_ in 'ab':
    for q_, m_, c_ in zip(g.question_id, g['model_' + s_], g['conversation_' + s_]):
        rows_ += [(q_, m_, t_, c_[2 * t_ - 1]['content'], c_[2 * t_ - 2]['content']) for t_ in (1, 2)]
A = pd.DataFrame(rows_, columns=['q', 'm', 't', 'ans', 'user'])
print('answer texts in the GPT-4 file', len(A), '| distinct (question, model, turn)',
      A[['q', 'm', 't']].drop_duplicates().shape[0], '| with more than one text',
      int((A.groupby(['q', 'm', 't']).ans.nunique() > 1).sum()))
A = A.drop_duplicates(['q', 'm', 't']).reset_index(drop=True)
A['n'] = [len(enc.encode(x)) for x in A.ans]
prof = A.groupby('m').agg(med1=('n', lambda x: x[A.loc[x.index, 't'] == 1].median()),
                          med2=('n', lambda x: x[A.loc[x.index, 't'] == 2].median()),
                          p90=('n', lambda x: x.quantile(0.9)), mx=('n', 'max'),
                          over700=('n', lambda x: int((x >= 700).sum())))
print('answer lengths, cl100k tokens, by model (median turn 1, turn 2, 90th pct, max, >= 700)')
print(prof.round(1))
print('answers >= 700 tokens', int((A.n >= 700).sum()), '| empty', int((A.ans.str.strip() == '').sum()))
REF = r"(?i)\b(?:I'm sorry|I apologi[sz]e|as an AI|I cannot|I can't)\b"
A['ref'] = A.ans.str.contains(REF)
print('refusal or apology markers', int(A.ref.sum()), A[A.ref].m.value_counts().to_dict())
# Hand labels from reading all 22 marker hits with their question (question, model, turn).
REF_DECLINE = {(93, 'vicuna-13b-v1.2', 1), (100, 'claude-v1', 1), (100, 'claude-v1', 2), (133, 'llama-13b', 1),
               (144, 'vicuna-13b-v1.2', 2), (156, 'gpt-3.5-turbo', 2), (102, 'claude-v1', 1)}
REF_DISCLAIM = {(82, 'gpt-3.5-turbo', 2), (91, 'vicuna-13b-v1.2', 2), (92, 'gpt-4', 2), (100, 'gpt-3.5-turbo', 1),
                (100, 'vicuna-13b-v1.2', 1), (100, 'vicuna-13b-v1.2', 2), (147, 'gpt-3.5-turbo', 2),
                (100, 'gpt-4', 1)}
hitkeys = set(map(tuple, A[A.ref][['q', 'm', 't']].values.tolist()))
assert REF_DECLINE | REF_DISCLAIM <= hitkeys
print('  read: decline or do not answer', len(REF_DECLINE), '| AI disclaimer, then answer', len(REF_DISCLAIM),
      '| not a refusal (sympathy, apology for an error, the phrase used in an answer)',
      len(hitkeys) - len(REF_DECLINE) - len(REF_DISCLAIM))
print('  precision of the markers as refusals:', wilson(len(REF_DECLINE), len(hitkeys)))
end_ = A.ans.str.strip()
A['noend'] = (end_ != '') & ~end_.str.contains(r'[.!?:;)\]"\'`*>}|]$')
print('answers that do not end in punctuation', int(A.noend.sum()))
NE = A[A.noend].sample(20, random_state=0)
# Hand labels: the 20 sampled endings are lists, CSV rows, formulas, titles, poems and bare answers; truncated: 0.
print('  20 read (seed 0): truncated 0; read as complete lists, CSV rows, formulas, titles, bare answers;',
      wilson(0, 20))
# Hand labels from reading all answers of 700 tokens or more: stop mid-sentence, mid-word or mid-number, or loop until cut off.
CUT = {(94, 'llama-13b', 1), (113, 'vicuna-13b-v1.2', 1), (113, 'vicuna-13b-v1.2', 2), (123, 'llama-13b', 1),
       (139, 'llama-13b', 1), (139, 'llama-13b', 2), (139, 'vicuna-13b-v1.2', 1), (139, 'vicuna-13b-v1.2', 2),
       (141, 'llama-13b', 2), (142, 'llama-13b', 2), (143, 'llama-13b', 2), (145, 'llama-13b', 1),
       (145, 'llama-13b', 2), (146, 'llama-13b', 1), (149, 'llama-13b', 1), (151, 'llama-13b', 1),
       (153, 'llama-13b', 2), (158, 'llama-13b', 2), (132, 'llama-13b', 1)}
long_ = set(map(tuple, A[A.n >= 700][['q', 'm', 't']].values.tolist()))
assert CUT <= long_
print('  answers >= 700 tokens read:', len(long_), '| cut off or looping', len(CUT),
      pd.Series([m_ for _, m_, _ in CUT]).value_counts().to_dict())
print('  token counts at which the cut answers stop (cl100k):',
      sorted(A.set_index(['q', 'm', 't']).loc[sorted(CUT)].n.tolist()))

# Error analysis: 30 losing answers under expert votes, read beside the question and the winning answer.
ev = h[h.judge.str.startswith('expert') & h.winner.isin(['model_a', 'model_b'])].copy()
ev['loser'] = np.where(ev.winner == 'model_a', ev.model_b, ev.model_a)
LS = ev.drop_duplicates(['question_id', 'loser', 'turn'])
print('decisive expert votes', len(ev), '| distinct losing answers', len(LS))
SMP = LS.sample(30, random_state=0)
smp_keys = [(int(q_), l_, int(t_)) for q_, l_, t_ in zip(SMP.question_id, SMP.loser, SMP.turn)]
# Open coding, one reader's labels (first pass, no second reader).
TAGS = {
    'wrong answer (arithmetic, fact, misread task)': [(113, 'alpaca-13b', 2), (120, 'vicuna-13b-v1.2', 1),
        (143, 'llama-13b', 1), (108, 'vicuna-13b-v1.2', 2), (108, 'llama-13b', 2), (114, 'gpt-3.5-turbo', 1)],
    'ignores a stated constraint (length, form)': [(99, 'gpt-3.5-turbo', 2), (82, 'gpt-4', 1),
        (84, 'gpt-3.5-turbo', 1), (87, 'llama-13b', 2)],
    'thin, vague or generic': [(100, 'llama-13b', 2), (155, 'alpaca-13b', 1), (97, 'llama-13b', 1),
        (149, 'llama-13b', 2)],
    'repetition loop': [(158, 'llama-13b', 2), (150, 'llama-13b', 2)],
    'AI disclaimer breaks the requested role': [(100, 'gpt-3.5-turbo', 1)],
    'no clear defect: a close call': [(155, 'gpt-4', 1), (133, 'alpaca-13b', 1), (84, 'alpaca-13b', 1),
        (85, 'gpt-3.5-turbo', 2), (98, 'gpt-4', 2), (123, 'gpt-3.5-turbo', 1), (89, 'gpt-3.5-turbo', 1),
        (150, 'gpt-4', 1), (129, 'gpt-3.5-turbo', 2)],
    'no clear defect: the loser reads better than the winner': [(97, 'claude-v1', 1), (123, 'claude-v1', 2),
        (101, 'claude-v1', 1), (106, 'gpt-4', 2)],
}
tagged = [k for v in TAGS.values() for k in v]
assert sorted(tagged) == sorted(smp_keys) and len(set(tagged)) == 30
print('open coding of 30 losing answers (seed 0):', {k: len(v) for k, v in TAGS.items()})
# Second pass by the same reader with a written codebook (not blind: the first labels were known).
# Only the labels that changed are listed; every other key keeps its first-pass tag.
CHANGED = {(89, 'gpt-3.5-turbo', 1): 'no clear defect: the loser reads better than the winner',
           (106, 'gpt-4', 2): 'no clear defect: a close call'}
first = {k: t for t, v in TAGS.items() for k in v}
second = {k: CHANGED.get(k, t) for k, t in first.items()}
cats = sorted(TAGS)
po = np.mean([first[k] == second[k] for k in first])
pf = pd.Series(list(first.values())).value_counts(normalize=True)
ps = pd.Series(list(second.values())).value_counts(normalize=True)
pe = sum(pf.get(c, 0) * ps.get(c, 0) for c in cats)
print('error analysis second pass: same label %d of %d, Cohen kappa %.2f; changed:' % (
    sum(first[k] == second[k] for k in first), len(first), (po - pe) / (1 - pe)), {k: (first[k], v) for k, v in CHANGED.items()})
nodef = len(TAGS['no clear defect: a close call']) + len(TAGS['no clear defect: the loser reads better than the winner'])
print('  with a nameable defect', 30 - nodef, '| no clear defect', wilson(nodef, 30))
print('  sample by model', SMP.loser.value_counts().to_dict(), '| by turn', SMP.turn.value_counts().to_dict())

# ---------------------------------------------------------------- Dolly numbers for the gate trail (8.8, 8.9)
# Counted as in code/ch01.py: each field encoded on its own, then summed per row.
# The other trail numbers come from the chapter scripts named in the trail table.
dolly = pd.read_json(DATA + 'dolly.jsonl', lines=True)
ntok = lambda xs: np.array([len(x) for x in enc.encode_ordinary_batch(list(xs))])
dt = ntok(dolly.instruction) + ntok(dolly.context) + ntok(dolly.response)
ctx = dolly.category.isin(['closed_qa', 'information_extraction', 'summarization'])
print('dolly rows', len(dolly), '| categories', dolly.category.nunique(), '| tokens (cl100k_base)', int(dt.sum()),
      '| median per row', np.median(dt), '| rows over 2,048', int((dt > 2048).sum()))
print('closed_qa rows', (dolly.category == 'closed_qa').sum(), round((dolly.category == 'closed_qa').mean(), 3),
      '| passage categories: share of rows', round(ctx.mean(), 3), 'share of tokens', round(dt[ctx.values].sum() / dt.sum(), 3))
up = 19 + 224 + 30
print('upper bound on rows dropped: 19 (Ch 2) + 224 (Ch 3) + 30 (Ch 1, 2) =', up, f'= {up / len(dolly):.1%}')

# ---------------------------------------------------------------- figures
apply()

# Figure 8.1: agreement
fig, (a1, a2) = new_fig(1, 2, w=6.9, h=4.2, gridspec_kw={'width_ratios': [1, 1.5]})
vals = [agree(ex)[0], agree(ex)[2], agree(hh)[0], agree(hh)[2]]
xs = [0, 1, 2.6, 3.6]
cols = [BLUE, BLUE, GREY, GREY]
bars = a1.bar(xs, [v * 100 for v in vals], color=cols, width=0.8)
for b, v, hatch in zip(bars, vals, ['', '//', '', '//']):
    b.set_hatch(hatch); b.set_edgecolor('white')
    a1.text(b.get_x() + b.get_width() / 2, v * 100 + 1.5, f'{v*100:.0f}%', ha='center', fontsize=9.5)
a1.set_xticks(xs); a1.set_xticklabels(['ties\nin', 'ties\nout'] * 2, fontsize=8.8)
a1.set_ylim(0, 112); a1.set_yticks(range(0, 101, 20)); a1.set_ylabel('Agreement (%)')
a1.text(0.5, 104, 'GPT-4 vs\nexpert', ha='center', fontsize=9, color=BLUE, fontweight='bold')
a1.text(3.1, 104, 'Expert vs\nexpert', ha='center', fontsize=9, color=GREY, fontweight='bold')
a1.grid(axis='x', visible=False)
bc = excat.sort_values('g4_expert')
a2.barh(range(8), bc.g4_expert * 100, color=BLUE, height=0.7, label='GPT-4 vs expert')
a2.plot(bc.expert_expert * 100, range(8), 'D', color=ORANGE, ms=6, mec='white', mew=0.8,
        label='expert vs expert', zorder=5)
for i, v in enumerate(bc.g4_expert):
    a2.text(101.5, i, f'{v*100:.0f}%', va='center', fontsize=9)
a2.set_yticks(range(8)); a2.set_yticklabels(bc.index, fontsize=9.5)
a2.set_xlim(50, 110); a2.set_xticks(range(50, 101, 10)); a2.set_xlabel('Agreement, ties out (%)')
a2.legend(loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=8.5, frameon=False,
          handletextpad=0.4, columnspacing=1.2)
a2.grid(axis='y', visible=False)
finish(fig, a1, title='GPT-4 agrees with experts as often as experts agree',
       subtitle='MT-Bench pairwise votes, both turns; right: by question category',
       path=IMG + 'ch08_fig_01.png')

# Figure 8.2: length
fig, ax = new_fig(w=6.9, h=4.4)
labels = ['1 to 1.25', '1.25 to 1.5', '1.5 to 2', '2 or more']
for nm, col, off, lab in [('human', GREY, -0.12, 'Human judges'), ('gpt4', ORANGE, 0.12, 'GPT-4 judge')]:
    t = lenres[nm]
    ax.plot(np.arange(4) + off, t['mean'] * 100, 'o-', color=col, label=lab, ms=7)
    for i, (v, n) in enumerate(zip(t['mean'], t['size'])):
        ax.text(i + off, v * 100 + (2.5 if (nm == 'gpt4' or i == 3) else -5.5), f'n={n}', ha='center', fontsize=8, color=col)
ax.axhline(50, color=GREY, lw=1, ls='--')
ax.text(1.5, 46.5, 'no length effect', fontsize=8.5, color=GREY, ha='center')
ax.set_xticks(range(4)); ax.set_xticklabels(labels)
ax.set_xlabel('Length ratio, longer to shorter answer (cl100k_base tokens)')
ax.set_ylabel('Votes won by the longer answer (%)')
ax.set_ylim(35, 100); ax.legend(loc='upper left')
finish(fig, ax, title='The GPT-4 judge rewards length more than people do',
       subtitle='Decisive MT-Bench votes between the four stronger models',
       path=IMG + 'ch08_fig_02.png')

# Figure 8.3: win rates with bootstrap intervals
fig, ax = new_fig(w=6.9, h=4.4)
order = boot['human'].index.tolist()
for nm, col, off, lab in [('human', GREY, -0.15, 'Human judges'), ('gpt4', BLUE, 0.15, 'GPT-4 judge')]:
    o = boot[nm].reindex(order)
    y = np.arange(len(order)) + off
    ax.errorbar(o.win_rate * 100, y, xerr=[(o.win_rate - o.lo) * 100, (o.hi - o.win_rate) * 100],
                fmt='o', color=col, ecolor=col, elinewidth=2, capsize=0, ms=6, label=lab)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
ax.invert_yaxis(); ax.set_xlim(0, 100)
ax.set_xlabel('Win rate against the other five models (%), ties count half')
ax.axhspan(0.5, 2.5, color=ORANGE, alpha=0.08, lw=0)
ax.text(2, 1.5, 'human order of these\ntwo flips in 47% of\nresamples', fontsize=8.5, color=ORANGE, va='center')
ax.legend(loc='lower right'); ax.grid(axis='y', visible=False)
finish(fig, ax, title='Two models tie under human judges and separate under GPT-4',
       subtitle='MT-Bench, 95% intervals from 2,000 resamples of the 80 questions',
       path=IMG + 'ch08_fig_03.png')
import shutil
shutil.copy(IMG + 'ch08_fig_03.png', IMG + 'backcover.png')   # the back cover reuses Figure 8.3

# Figure 8.4: go / fix / stop tree for a fine-tuning set
fig, ax = plt.subplots(figsize=(6.9, 5.4))
ax.axis('off'); ax.grid(False); ax.set_xlim(0, 100); ax.set_ylim(0, 100)


def box(x, y, w, hgt, text, fc, fs=8.6, tc='white'):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - hgt / 2), w, hgt, boxstyle='round,pad=0.3,rounding_size=1.4',
                                fc=fc, ec='none'))
    ax.text(x, y, text, ha='center', va='center', color=tc, fontsize=fs, linespacing=1.25)


def arrow(p, q, lab=None, side='right'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=GREY, lw=1.4))
    if lab:
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        ax.text(mx + (1.2 if side == 'right' else -1.2), my + 1.2, lab, fontsize=8.2, color=GREY,
                ha='left' if side == 'right' else 'right')


qx, lx, qw, lw_ = 30, 80, 44, 33
qy = [90, 70, 50, 30]
Q = ['License and consent allow\nthe intended use? (Gate 1)',
     'Records valid, deduplicated,\nwithin length? (Gate 2)',
     'Contents match the use:\ntask mix, language? (Gate 3)',
     'Free of eval overlap, PII and\nuntrusted labels? (Gate 4)']
L_ = [('Stop: ask the owner or\nchoose other data (Ch 2)', ORANGE),
      ('Fix: filter, dedup, trim;\nrerun Gate 2 (Ch 2, 3)', BLUE),
      ('Collect more: write rows\nfor missing tasks (Ch 4, 5)', BLUE),
      ('Fix: drop overlap and PII\nrows; relabel (Ch 5 to 7)', BLUE)]
for y, q, (lt, lc) in zip(qy, Q, L_):
    box(qx, y, qw, 12, q, GREY)
    box(lx, y, lw_, 11, lt, lc, fs=8.3)
    arrow((qx + qw / 2 + 0.8, y), (lx - lw_ / 2 - 0.8, y), 'no')
for y0, y1 in zip(qy, qy[1:]):
    arrow((qx, y0 - 6.6), (qx, y1 + 6.6), 'yes')
arrow((qx, qy[-1] - 6.6), (qx, 13.2), 'yes')
box(qx, 7.5, qw, 10, 'Go: fine-tune, then judge the\noutputs (sections 8.2 to 8.7)', GREEN)
ax.text(lx, 15.5, 'After any fix or new rows,\nreturn to the gate that failed', ha='center', fontsize=8.4,
        color=GREY, va='center')
fig.text(0.04, 0.985, 'Each gate either passes or names an action', fontsize=14, fontweight='bold', va='top')
fig.text(0.04, 0.94, 'Go, fix, collect more or stop for a fine-tuning set', fontsize=11, color='#7a7a7a', va='top')
fig.subplots_adjust(top=0.9, bottom=0.01, left=0.01, right=0.99)
fig.savefig(IMG + 'ch08_fig_04.png')
plt.close(fig)
print('figures written: ch08_fig_01 to ch08_fig_04')
