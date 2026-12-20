"""Chapter 5. Instruction, preference and eval sets.
Companion code for 'Inspecting LLM Data: What Did the Model Read?'. Recomputes every number in
Chapter 5 and redraws Figures 5.1 to 5.4.
Data: databricks-dolly-15k (dolly.jsonl), UltraFeedback binarized test_prefs
(uf_test_prefs.parquet), MMLU-Redux 2.0 (mmlu_redux/*.arrow).
Token counts use tiktoken cl100k_base throughout."""
import os
ROOT = os.environ.get('LLMEDA_ROOT') or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))
import sys
import glob
import re
import numpy as np
import pandas as pd
import pyarrow.ipc as ipc
import tiktoken
from scipy.stats import chisquare, binomtest, spearmanr
from matplotlib.patches import Patch

sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, LIGHT

DATA = os.path.join(ROOT, 'data')
IMG = os.path.join(ROOT, 'images')
enc = tiktoken.get_encoding('cl100k_base')


def ntok(texts):
    return [len(t) for t in enc.encode_batch(list(texts), disallowed_special=())]


def words(s):
    return re.findall(r"[a-z']+", s.lower())


def opening(s, k=2):
    return ' '.join(words(s)[:k])


# ============================================================ 5.1 Dolly balance
d = pd.read_json(os.path.join(DATA, 'dolly.jsonl'), lines=True)
print('Dolly rows', len(d), 'columns', list(d.columns))
for c in ['instruction', 'context', 'response']:
    d[c + '_tok'] = ntok(d[c])
d['all_tok'] = d[['instruction_tok', 'context_tok', 'response_tok']].sum(axis=1)
d['has_ctx'] = d.context.str.strip().ne('')
g = d.groupby('category').agg(
    n=('category', 'size'), ctx_rows=('has_ctx', 'sum'),
    ins_med=('instruction_tok', 'median'), ctx_med=('context_tok', 'median'),
    resp_med=('response_tok', 'median'), tok=('all_tok', 'sum'))
g['row_share'] = g.n / g.n.sum()
g['tok_share'] = g.tok / g.tok.sum()
g = g.sort_values('n', ascending=False)
print(g.round(3).to_string())
print('largest / smallest category', g.n.max(), '/', g.n.min(), '=',
      round(g.n.max() / g.n.min(), 2))
print('total tokens (cl100k):', int(d.all_tok.sum()),
      '| instruction', int(d.instruction_tok.sum()),
      '| context', int(d.context_tok.sum()),
      '| response', int(d.response_tok.sum()))
ctxcats = ['closed_qa', 'information_extraction', 'summarization']
print('context categories: row share', round(g.loc[ctxcats, 'row_share'].sum(), 3),
      '| token share', round(g.loc[ctxcats, 'tok_share'].sum(), 3))
rs = d.groupby('category').response_tok.sum() / d.response_tok.sum()
print('share of response tokens', rs.round(3).to_dict())
print('response tokens: median', d.response_tok.median(),
      '| 95th pct', d.response_tok.quantile(0.95), '| max', d.response_tok.max())
short = d[d.response_tok <= 3]
print('responses of 3 tokens or fewer', len(short), short.category.value_counts().to_dict())

# Figure 5.1: rows vs tokens by category
apply()
fig, axs = new_fig(1, 2, w=6.9, h=4.4, sharey=True)
order = g.index[::-1]
lab = [c.replace('_', ' ') for c in order]
colr = [ORANGE if c in ctxcats else BLUE for c in order]
axs[0].barh(lab, g.loc[order, 'row_share'] * 100, color=BLUE)
axs[1].barh(lab, g.loc[order, 'tok_share'] * 100, color=colr)
for ax, col in zip(axs, ['row_share', 'tok_share']):
    for y, v in enumerate(g.loc[order, col] * 100):
        ax.text(v + 0.4, y, f'{v:.1f}', va='center', fontsize=9)
    ax.set_xlim(0, 29)
    ax.grid(axis='y', visible=False)
axs[0].set_xlabel('share of rows (%)')
axs[1].set_xlabel('share of tokens, all fields (%)')
finish(fig, axs, title='Three categories hold 30% of rows and 60% of tokens',
       subtitle='databricks-dolly-15k, 15,011 rows; cl100k_base tokens; orange: rows with a passage',
       path=os.path.join(IMG, 'ch05_fig_01.png'))

# ============================================================ 5.2 labels vs neighbors
cache = os.path.join(DATA, 'cache_ch05_dolly_instr_emb.npy')
if not os.path.exists(cache):
    from sentence_transformers import SentenceTransformer
    mdl = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu',
                              cache_folder=os.path.join(DATA, 'hf_cache'))
    E = mdl.encode(d.instruction.tolist(), batch_size=128,
                   normalize_embeddings=True, show_progress_bar=False)
    np.save(cache, E.astype(np.float32))
E = np.load(cache)
K = 10
idx = np.zeros((len(E), K), int)
for s in range(0, len(E), 2000):
    S = E[s:s + 2000] @ E.T
    S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = -2
    idx[s:s + 2000] = np.argpartition(-S, K, axis=1)[:, :K]
codes, uniq = pd.factorize(d.category)
uniq = np.asarray(uniq, dtype=object)
nbc = codes[idx]
d['agree'] = (nbc == codes[:, None]).mean(1)
cnt = np.stack([(nbc == k).sum(1) for k in range(len(uniq))], 1)
d['maj'] = uniq[cnt.argmax(1)]
d['majn'] = cnt.max(1)
d['flag'] = (d.maj != d.category) & (d.majn >= 7)
chance = (d.category.value_counts(normalize=True) ** 2).sum()
print('kNN (k=10, MiniLM on instructions): mean agreement', round(d.agree.mean(), 3),
      '| chance', round(chance, 3))
print('flagged (7+ of 10 neighbors share one other category):', int(d.flag.sum()),
      round(d.flag.mean() * 100, 2), '%')
a = d.groupby('category').agg(agree=('agree', 'mean'), flagged=('flag', 'sum'))
print(a.round(3).to_string())
fl = d[d.flag]
pair = fl.category.where(fl.category < fl.maj, fl.maj) + ' | ' + \
    fl.maj.where(fl.category < fl.maj, fl.category)
print('flagged pairs (either direction):', pair.value_counts().head(5).to_dict())
gq = ((fl.category == 'general_qa') & (fl.maj == 'open_qa')) | \
    ((fl.category == 'open_qa') & (fl.maj == 'general_qa'))
print('general_qa <-> open_qa among flagged', int(gq.sum()),
      round(gq.mean() * 100, 1), '%')
ctxq = fl.category.isin(ctxcats) & (fl.maj == 'open_qa')
print('context categories whose neighbors say open_qa', int(ctxq.sum()))
print('flags in passage categories', int(fl.category.isin(ctxcats).sum()))
pd.set_option('display.max_colwidth', 100)
print('20 random flags (seed 0), read by hand in section 5.2:')
print(fl.sample(20, random_state=0)[['category', 'maj', 'majn', 'instruction']].to_string())

# Figure 5.2: agreement by category
fig, ax = new_fig(w=6.9, h=4.2)
a2 = a.sort_values('agree')
labs = [c.replace('_', ' ') for c in a2.index]
cols = [ORANGE if c in ctxcats else BLUE for c in a2.index]
ax.barh(labs, a2.agree * 100, color=cols)
ax.axvline(chance * 100, color=GREY, lw=1.5, ls='--')
ax.set_ylim(-0.6, len(a2) + 0.1)
ax.text(chance * 100 + 0.8, len(a2) - 0.35, f'chance {chance*100:.0f}%', color=GREY,
        fontsize=9, va='center')
for y, v in enumerate(a2.agree * 100):
    ax.text(v + 0.8, y, f'{v:.0f}%', va='center', fontsize=9)
ax.set_xlim(0, 85)
ax.set_xlabel('mean share of 10 nearest instructions with the same category (%)')
ax.grid(axis='y', visible=False)
finish(fig, ax, title='Outside classification, most neighbors carry another label',
       subtitle='Dolly instructions, all-MiniLM-L6-v2 embeddings; orange: context categories',
       path=os.path.join(IMG, 'ch05_fig_02.png'))

# ============================================================ 5.3 templates, diversity
print('instruction openings (first 2 words):',
      d.instruction.map(opening).value_counts().head(6).to_dict())
first4 = d.instruction.str.lower().str.split().str[:4].str.join(' ')
print('instruction first 4 words:', first4.value_counts().head(5).to_dict())
print('instructions starting "identify which instrument is string or percussion":',
      int(d.instruction.str.lower().str.startswith(
          'identify which instrument is string or percussion').sum()))

u = pd.read_parquet(os.path.join(DATA, 'uf_test_prefs.parquet'))
u['ch'] = u.chosen.map(lambda m: m[-1]['content'])
u['rj'] = u.rejected.map(lambda m: m[-1]['content'])
print('UF rows', len(u), '| turns per chosen', u.chosen.map(len).value_counts().to_dict())
for name, ser in [('Dolly responses', d.response), ('UF chosen', u.ch),
                  ('UF rejected', u.rj)]:
    o = ser.map(opening).value_counts()
    print(f'{name}: top-10 two-word openings cover {o.head(10).sum()/len(ser):.3f};',
          o.head(5).to_dict())


def distinct(ser, n, k=1000, w=50, seed=0):
    ser = ser[ser.map(lambda s: len(words(s))) >= w]
    pick = np.random.default_rng(seed).choice(len(ser), k, replace=False)
    grams = []
    for s in ser.iloc[pick]:
        t = words(s)[:w]
        grams += [tuple(t[i:i + n]) for i in range(len(t) - n + 1)]
    return len(set(grams)) / len(grams), len(ser)


for name, ser in [('Dolly responses', d.response), ('UF chosen', u.ch),
                  ('UF rejected', u.rj)]:
    r = [distinct(ser, n) for n in (1, 2, 3)]
    print(f'{name}: eligible {r[0][1]}, distinct-1/2/3 =',
          [round(x[0], 3) for x in r])
for pat in [r'\bas an ai\b', r'^\W*sure\b', r'^\W*(?:certainly|of course)\b']:
    print('pattern', pat, [round(s.str.lower().str.contains(pat).mean() * 100, 2)
                           for s in (d.response, u.ch, u.rj)])
_dl = d.response.str.lower()
print('Dolly responses with "as an AI":', int(_dl.str.contains(r'\bas an ai\b').sum()),
      '| starting with "Sure":', int(_dl.str.contains(r'^\W*sure\b').sum()),
      '| either:', int((_dl.str.contains(r'\bas an ai\b') | _dl.str.contains(r'^\W*sure\b')).sum()))

# ------------------------------------------------------------ 5.3 a fully synthetic set: Alpaca (text-davinci-003, Self-Instruct style)
al = pd.read_parquet(os.path.join(DATA, 'alpaca.parquet'))
print('Alpaca rows', len(al), '| with an input field', round((al.input != '').mean(), 3))
oa = al.output.map(opening).value_counts()
print(f'Alpaca outputs: top-10 two-word openings cover {oa.head(10).sum()/len(al):.3f};', oa.head(5).to_dict())
print('Alpaca outputs with no word at all (numbers, symbols, code):', int((al.output.map(lambda t: len(words(t))) == 0).sum()),
      '| empty:', int((al.output.str.strip() == '').sum()))
_nw = al.output.map(lambda t: len(words(t))) == 0
print('Alpaca outputs with no Latin-letter word but letters of another script:',
      int(sum(n and any(ch.isalpha() and not ch.isascii() for ch in t) for t, n in zip(al.output, _nw))),
      f'| top-10 openings among outputs with words, share of all outputs {al.output[~_nw].map(opening).value_counts().head(10).sum()/len(al):.3f}')
ra = [distinct(al.output, n) for n in (1, 2, 3)]
print(f'Alpaca outputs: eligible {ra[0][1]}, distinct-1/2/3 =', [round(x[0], 3) for x in ra])
for pat in [r'\bas an ai\b', r'^\W*sure\b']:
    print('Alpaca pattern', pat, round(al.output.str.lower().str.contains(pat).mean() * 100, 2))


def lcs_len(x, y):
    prev = [0] * (len(y) + 1)
    for xi in x:
        cur = [0]
        for j, yj in enumerate(y):
            cur.append(prev[j] + 1 if xi == yj else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(x, y):
    m_ = lcs_len(x, y)
    return 0.0 if m_ == 0 else 2 * m_ / (len(x) + len(y))


for name, ser in [('Dolly', d.instruction), ('Alpaca', al.instruction)]:
    oi = ser.map(opening).value_counts()
    smp = [t for t in ser.sample(1000, random_state=0).map(words) if t]
    best = np.zeros(len(smp))
    for i in range(len(smp)):
        for j in range(i + 1, len(smp)):
            r_ = rouge_l(smp[i], smp[j])
            best[i] = max(best[i], r_); best[j] = max(best[j], r_)
    print(f'{name} instructions: top-10 openings cover {oi.head(10).sum()/len(ser):.3f}', oi.head(5).to_dict(),
          f'| 1,000-row sample: nearest-neighbor ROUGE-L >= 0.7 for {(best >= 0.7).mean():.3f},',
          f'median nearest neighbor {np.median(best):.3f}')

# ============================================================ 5.4 chat-format validity
def roles(msgs):
    return '>'.join(x['role'] for x in msgs)


nmsg = 0
for f in ['chosen', 'rejected', 'messages']:
    keys = {tuple(sorted(x.keys())) for msgs in u[f] for x in msgs}
    rr = {x['role'] for msgs in u[f] for x in msgs}
    nmsg += int(u[f].map(len).sum())
    empty = int(u[f].map(lambda msgs: any(x['content'].strip() == '' for x in msgs)).sum())
    print(f'chat format {f}: role orders', u[f].map(roles).value_counts().to_dict(), '| keys', keys,
          '| roles', sorted(rr), '| records with an empty or whitespace-only turn', empty)
print('messages checked', nmsg)
print('messages identical to chosen', sum(list(a) == list(b) for a, b in zip(u.messages, u.chosen)))
print('prompt equals first user turn: chosen', int(u.prompt.eq(u.chosen.map(lambda x: x[0]['content'])).sum()),
      '| rejected', int(u.prompt.eq(u.rejected.map(lambda x: x[0]['content'])).sum()))
MK = r"(?m)^\s*(?:User|Assistant|Human)\s*:|</s>"
hc, hr = u.ch.str.contains(MK), u.rj.str.contains(MK)
print('role or end-of-text markers inside answers: chosen', int(hc.sum()), '| rejected', int(hr.sum()),
      '| containing </s>:', int(u.ch.str.contains('</s>').sum() + u.rj.str.contains('</s>').sum()))
# Hand labels from reading all 27 hits with their prompts (row index in the split).
# Legitimate: row 1931 chosen (a sample terminal session the prompt asked for);
# row 1708 rejected (a chat quoted because the task asks about it). All others: the model wrote past its turn.
LEGIT = {('chosen', 1931), ('rejected', 1708)}
hits = [('chosen', i) for i in u.index[hc]] + [('rejected', i) for i in u.index[hr]]
assert LEGIT <= set(hits)
art = [h for h in hits if h not in LEGIT]
print('read: artifacts', len(art), '| chosen', sum(h[0] == 'chosen' for h in art),
      '| rejected', sum(h[0] == 'rejected' for h in art), '| legitimate', len(LEGIT),
      '| artifacts with </s>', sum(('</s>' in (u.ch if h[0] == 'chosen' else u.rj)[h[1]]) for h in art))

# ------------------------------------------------------------ 5.4 tool calls: hermes-function-calling-v1, single-turn file
import json
from collections import Counter
HF = json.load(open(os.path.join(DATA, 'hermes_fc_singleturn.json')))
CALL = re.compile(r'<tool_call>\s*(.*?)\s*</tool_call>', re.S)
TY = {'string': str, 'integer': int, 'number': (int, float), 'boolean': bool, 'array': list, 'object': dict}


def check_call(call, spec):
    """First failed check for one call against its tool schemas, or 'ok'."""
    try:
        c = json.loads(call)
    except ValueError:
        return 'not JSON'
    if c.get('name') not in spec:
        return 'unknown tool'
    p, a = spec[c['name']], c.get('arguments', {})
    if not isinstance(a, dict):
        return 'arguments not an object'
    if any(k not in a for k in p.get('required', [])):
        return 'missing required'
    props = p.get('properties', {})
    if any(k not in props for k in a):
        return 'unknown argument'
    for k, v in a.items():
        t = props[k].get('type')
        if t in TY and (not isinstance(v, TY[t]) or (isinstance(v, bool) and t in ('integer', 'number'))):
            return 'wrong type'
        if 'enum' in props[k] and v not in props[k]['enum']:
            return 'not in enum'
    return 'ok'


tc = Counter(); tc_rows = Counter(); enum_kind = Counter()
for r in HF:
    spec = {t['function']['name']: t['function'].get('parameters') or {} for t in json.loads(r['tools'])}
    grp = 'information extraction' if r['category'] == 'Information Extraction' else 'other'
    tc_rows[grp] += 1
    calls = CALL.findall(r['conversations'][-1]['value'])
    if not calls:
        tc[(grp, 'no call')] += 1
    for c in calls:
        v = check_call(c, spec)
        tc[(grp, 'calls')] += 1
        tc[(grp, v)] += 1
        if v == 'not in enum':
            c = json.loads(c); p = spec[c['name']]['properties']
            for a, val in c['arguments'].items():
                if 'enum' in p.get(a, {}) and val not in p[a]['enum']:
                    enum_kind['schema enum [null]' if p[a]['enum'] == [None] else 'schema enum ' + str(p[a]['enum'])] += 1
                    break
        if v == 'not JSON':
            tc[(grp, 'starts with a literal backslash n')] += c.startswith('\\n')
print('\n5.4 tool calls, records', len(HF), dict(tc_rows))
for k in sorted(tc):
    print('  ', k, tc[k])
print('   enum failures by schema', dict(enum_kind))

# ------------------------------------------------------------ 5.4 reasoning traces and verifiable answers: s1K-1.1, GSM8K
s1 = pd.read_parquet(os.path.join(DATA, 's1k11.parquet'))
tr = s1.deepseek_thinking_trajectory.fillna('')
ntr = np.array([len(x) for x in enc.encode_ordinary_batch(tr.tolist())])
cjk = tr.str.contains('[\u4e00-\u9fff]')
print('\n5.4 s1K-1.1, DeepSeek-R1 traces: rows', len(s1), '| empty', int((tr.str.strip() == '').sum()),
      '| cl100k tokens median', np.median(ntr), 'p90', round(np.percentile(ntr, 90)), 'max', ntr.max(),
      '| think tags inside traces', int(tr.str.contains('<think>|</think>').sum()), '| with Chinese characters', int(cjk.sum()))
# 8 of the Chinese-character traces, drawn at random, were read: all 8 switch to Chinese in the middle
# of an English sentence (row indices below).
CJK_READ = [65, 548, 616, 853, 882, 894, 947, 957]
assert cjk[CJK_READ].all()
print('   traces read', CJK_READ)


def boxed(a):
    k = a.rfind('\\boxed{')
    if k < 0:
        return None
    d, o = 0, ''
    for ch in a[k + 7:]:
        if ch == '{':
            d += 1
        if ch == '}':
            if d == 0:
                break
            d -= 1
        o += ch
    return o


def norm_ans(x):
    if not isinstance(x, str):
        return None
    x = re.sub(r'\\text\{.*?\}|\\[,!;]|[\s,$]', '', x).rstrip('.')
    return x.lstrip('0') or '0'


at = s1.deepseek_attempt.fillna('')
bx = at.map(boxed)
num = s1.solution.fillna('').str.fullmatch(r'\s*-?[\d,]*\.?\d+\s*').astype(bool)
eq = pd.Series([norm_ans(x) == norm_ans(y) for x, y in zip(bx, s1.solution)])
gy = s1.deepseek_grade == 'Yes'
print('   answers with a boxed value', f'{bx.notna().mean():.1%}', '| grade', s1.deepseek_grade.value_counts().to_dict())
print('   numeric reference solutions', int(num.sum()), '| rule and grade agree', int((eq == gy)[num].sum()),
      '| grade yes, rule no', int((~eq & gy)[num].sum()), '| rule yes, grade no', int((eq & ~gy)[num].sum()))
print('   the disagreements (reference, boxed):', [(s1.solution[i], bx[i]) for i in s1.index[num & (eq != gy)]])
for f in ['gsm8k_train.parquet', 'gsm8k_test.parquet']:
    gq = pd.read_parquet(os.path.join(DATA, f))
    fin = gq.answer.str.split('####').str[-1].str.strip()
    print('  ', f, 'rows', len(gq), '| exactly one ####', int((gq.answer.str.count('####') == 1).sum()),
          '| final parses as an integer', int(fin.str.replace(',', '').str.fullmatch(r'-?\d+').sum()),
          '| with a thousands comma', int(fin.str.contains(',').sum()),
          '| calculator annotations', int(gq.answer.str.contains('<<').sum()))

# ============================================================ 5.5 preference pairs
u['ct'] = ntok(u.ch)
u['rt'] = ntok(u.rj)
u['m'] = u.score_chosen - u.score_rejected
print('score_chosen mean', round(u.score_chosen.mean(), 2), 'median', u.score_chosen.median(),
      '| score_rejected mean', round(u.score_rejected.mean(), 2), 'median',
      u.score_rejected.median())
print('margin counts', u.m.value_counts().sort_index().to_dict())
print('negative margins', int((u.m < 0).sum()), '| ties', int((u.m == 0).sum()),
      round((u.m == 0).mean() * 100, 1), '% | margin <= 0.5', int((u.m <= 0.5).sum()),
      round((u.m <= 0.5).mean() * 100, 1), '%')
print('median tokens chosen', u.ct.median(), 'rejected', u.rt.median(),
      '| equal length', int((u.ct == u.rt).sum()))
print('chosen longer, all pairs', round((u.ct > u.rt).mean(), 3))
nt = u[u.m > 0]
k, n = int((nt.ct > nt.rt).sum()), int((nt.ct != nt.rt).sum())
print('non-tie pairs', len(nt), '| chosen longer', k, 'of', n, 'with unequal length =',
      round(k / n, 3), '| binomial p', f'{binomtest(k, n).pvalue:.1e}')
rng = np.random.default_rng(0)
x = (nt.ct > nt.rt).values
bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
print('share of non-tie pairs with chosen longer', round(x.mean(), 3),
      '95% bootstrap', np.round(np.percentile(bs, [2.5, 97.5]), 3))
bins = [('tie (0)', u.m == 0), ('0.5 to 1', (u.m > 0) & (u.m <= 1)),
        ('1.5 to 3', (u.m > 1) & (u.m <= 3)), ('over 3', u.m > 3)]
rows = []
for lab_, mk in bins:
    s = u[mk]
    xs = (s.ct > s.rt).values
    b = [xs[rng.integers(0, len(xs), len(xs))].mean() for _ in range(2000)]
    rows.append((lab_, len(s), xs.mean(), *np.percentile(b, [2.5, 97.5]),
                 s.ct.median(), s.rt.median()))
mt = pd.DataFrame(rows, columns=['margin', 'pairs', 'longer', 'lo', 'hi', 'ct_med', 'rt_med'])
print(mt.round(3).to_string())
print('Spearman(log length ratio, margin)',
      round(spearmanr(np.log(u.ct.clip(lower=1) / u.rt.clip(lower=1)), u.m)[0], 3))
print('words instead of tokens: chosen longer', round(
    (u.ch.str.split().str.len() > u.rj.str.split().str.len()).mean(), 3))
same = u[u.ch.str.strip() == u.rj.str.strip()]
print('identical chosen and rejected text', len(same), '| scored differently',
      int((same.m != 0).sum()), '| margins', same.m.tolist(), '| max tokens',
      int(same.ct.max()))
print('empty rejected', int((u.rj.str.strip() == '').sum()), u[u.rj.str.strip() == '']
      [['score_chosen', 'score_rejected']].values.tolist())
print('chosen exactly 1,024 tokens', int((u.ct == 1024).sum()), '| rejected',
      int((u.rt == 1024).sum()), '| next longest chosen', int(u.ct[u.ct < 1024].max()))
cap = u[u.ct == 1024]
print('endings of the 1,024-token chosen responses', [c.rstrip()[-12:] for c in cap.ch])
print('margin floor of 1 keeps', int((u.m >= 1).sum()), 'pairs')
print('duplicate prompts', int(u.prompt.duplicated().sum()), '| distinct', u.prompt.nunique())

# Figure 5.3: margins and length share
fig, axs = new_fig(1, 2, w=6.9, h=4.4)
mc = u.m.value_counts().sort_index()
axs[0].bar(mc.index, mc.values, width=0.4,
           color=[ORANGE if v == 0 else BLUE for v in mc.index])
axs[0].set_xlabel('score margin, chosen minus rejected')
axs[0].set_ylabel('pairs')
axs[0].annotate(f'{mc.loc[0.0]} ties', xy=(0, mc.loc[0.0]), xytext=(3.2, 300),
                color=ORANGE, fontsize=10,
                arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.2))
axs[0].grid(axis='x', visible=False)
yy = np.arange(len(mt))
axs[1].errorbar(mt.longer * 100, yy, xerr=[(mt.longer - mt.lo) * 100, (mt.hi - mt.longer) * 100],
                fmt='o', color=BLUE, ecolor=BLUE, capsize=3)
axs[1].plot(mt.longer[:1] * 100, yy[:1], 'o', color=ORANGE)
axs[1].axvline(50, color=GREY, ls='--', lw=1.5)
axs[1].set_yticks(yy, [f'{a_}\n({b_} pairs)' for a_, b_ in zip(mt.margin, mt.pairs)])
axs[1].set_ylim(-0.6, len(mt) - 0.4)
axs[1].invert_yaxis()
axs[1].set_xlim(40, 70)
axs[1].set_xlabel('chosen is the longer response (%)')
axs[1].grid(axis='y', visible=False)
finish(fig, axs, title='A tie in seven, and the winner is longer more often',
       subtitle='UltraFeedback binarized test_prefs, 2,000 pairs; cl100k_base tokens; 95% bootstrap',
       path=os.path.join(IMG, 'ch05_fig_03.png'))

# ============================================================ 5.6 eval labels
fs = sorted(glob.glob(os.path.join(DATA, 'mmlu_redux', '*.arrow')))
m = pd.concat([ipc.open_stream(f).read_all().to_pandas().assign(
    subject=os.path.basename(f)[:-6]) for f in fs], ignore_index=True)
print('MMLU-Redux files', len(fs), '| rows', len(m), '| columns', list(m.columns))
print('rows per subject', m.subject.value_counts().unique().tolist())
print('error_type', m.error_type.value_counts().to_dict())
m['err'] = m.error_type.ne('ok')
print('flagged', int(m.err.sum()), round(m.err.mean() * 100, 2), '%')
bysub = m.groupby('subject').err.mean().sort_values(ascending=False)
print('top subjects', (bysub.head(6) * 100).round(0).to_dict())
print('subjects with no flag', int((bysub == 0).sum()), '| median subject',
      round(bysub.median() * 100, 1), '% | subjects at 10% or more', int((bysub >= 0.10).sum()))
print('virology types', m[m.subject == 'virology'].error_type.value_counts().to_dict())
wg = m.error_type == 'wrong_groundtruth'
print('ceiling for a model that is always right, scored on the MMLU key:',
      round(1 - wg.mean(), 4), '| virology', round(1 - wg[m.subject == 'virology'].mean(), 2))
print('answer key shares A-D', m.answer.value_counts(normalize=True).sort_index().round(4).to_dict(),
      '| chi-square p', f'{chisquare(m.answer.value_counts().sort_index()).pvalue:.1e}')
# The annotation fields themselves
print('correct_answer python types', m.correct_answer.dropna().map(
    lambda v: type(v).__name__).value_counts().to_dict())
print('correct_answer spellings', m.correct_answer.dropna().astype(str).value_counts().head(12).to_dict())


def norm(v):
    s = str(v).strip().upper()
    if s in 'ABCD' and len(s) == 1:
        return 'ABCD'.index(s)
    try:
        f = float(s)
        return int(f) if f in (0, 1, 2, 3) else None
    except ValueError:
        return None


m['ca'] = m.correct_answer.map(lambda v: None if pd.isna(v) else norm(v))
print('correct_answer filled', int(m.correct_answer.notna().sum()),
      '| parsed to one option', int(m.ca.notna().sum()))
okf = m[(~m.err) & m.correct_answer.notna()]
okp = okf[okf.ca.notna()]
print('ok rows with correct_answer', len(okf), '| parsed', len(okp),
      '| equal to key', int((okp.ca == okp.answer).sum()))
wgp = m[wg & m.ca.notna()]
print('wrong_groundtruth rows', int(wg.sum()), '| with a parsable correction', len(wgp),
      '| correction equal to key', int((wgp.ca == wgp.answer).sum()))
moj = m.potential_reason.fillna('').str.contains('â\u0080')
print('potential_reason with mojibake', int(moj.sum()))
_qc = m.question.value_counts()
print('question texts that appear more than once', int((_qc > 1).sum()),
      '| repeat rows', int(m.question.duplicated().sum()),
      '| repeat rows with the same four options',
      int(m.assign(_c=m.choices.map(tuple)).duplicated(['question', '_c']).sum()))
print('rows with two identical options', int(m.choices.map(
    lambda c: len(set(map(str, c))) < len(c)).sum()))
se = 1.96 * np.sqrt(0.7 * 0.3 / 100)
print('95% half-width of a 70% accuracy on 100 questions', round(se * 100, 1), 'points')
n_ok = int((~m.err).sum())
print('questions left if flagged rows are dropped', n_ok)

# Figure 5.4: flagged share by subject, top 15, stacked by type
top = bysub.head(15).index[::-1]
types = [('wrong_groundtruth', ORANGE, 'wrong key'),
         ('bad_question_clarity', BLUE, 'unclear question'),
         ('no_correct_answer', GREEN, 'no / several correct'),
         ('other', GREY, 'unclear options, expert')]
tt = m[m.subject.isin(top)].copy()
tt['t'] = tt.error_type.replace({'multiple_correct_answers': 'no_correct_answer',
                                 'bad_options_clarity': 'other', 'expert': 'other'})
ct = pd.crosstab(tt.subject, tt.t).reindex(top).fillna(0)
fig, ax = new_fig(w=6.9, h=5.2)
left = np.zeros(len(top))
for key, col, lab_ in types:
    v = ct[key].values if key in ct else np.zeros(len(top))
    ax.barh([s.replace('_', ' ') for s in top], v, left=left, color=col, label=lab_)
    left += v
for y, v in enumerate(left):
    ax.text(v + 0.6, y, f'{int(v)}', va='center', fontsize=9)
ax.set_xlim(0, 62)
ax.set_xlabel('questions flagged, of 100 per subject')
ax.grid(axis='y', visible=False)
ax.legend(loc='lower right', fontsize=9)
finish(fig, ax, title='Errors cluster: virology has 57 in 100, eight subjects none',
       subtitle='MMLU-Redux 2.0, 57 subjects × 100 questions; the 15 subjects with most flags',
       path=os.path.join(IMG, 'ch05_fig_04.png'))
print('done')
