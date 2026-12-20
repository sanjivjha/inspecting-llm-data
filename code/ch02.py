"""Chapter 2. First look at a text dataset.
Companion code for 'Inspecting LLM Data: What Did the Model Read?'. Recomputes every number in
Chapter 2 and redraws Figures 2.1 to 2.3. Token counts use tiktoken
cl100k_base. Language detection uses lingua (all languages); its results
are cached in data/cache_ch02_lang.pkl because a full run takes minutes.
Data: databricks-dolly-15k (CC BY-SA 3.0); MMLU-Redux 2.0 for one check."""
import os
ROOT = os.environ.get('LLMEDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, re, json, glob, pickle, unicodedata
import numpy as np
import pandas as pd
import pyarrow.ipc as ipc
import tiktoken
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN

D = os.path.join(ROOT, 'data', '')
IMG = os.path.join(ROOT, 'images', '')
enc = tiktoken.get_encoding('cl100k_base')
F = ['instruction', 'context', 'response']

# ---------------------------------------------------------------- 2.3 schema validity
raw = open(D + 'dolly.jsonl', 'rb').read()
lines = raw.split(b'\n')
lines = [l for l in lines if l.strip()]
bad = 0
recs = []
for l in lines:
    try:
        recs.append(json.loads(l))
    except ValueError:
        bad += 1
print('== 2.3 schema')
print('lines', len(lines), 'unparseable', bad, 'CRLF endings', raw.count(b'\r\n'))
print('key sets', pd.Series([tuple(sorted(r)) for r in recs]).value_counts().to_dict())
print('type sets', pd.Series([tuple(type(r[k]).__name__ for k in sorted(r)) for r in recs]).value_counts().to_dict())
d = pd.DataFrame(recs)
for c in F:
    s = d[c]
    print(c, 'empty', (s == '').sum(), 'whitespace-only', ((s.str.strip() == '') & (s != '')).sum(),
          'leading/trailing whitespace', (s != s.str.strip()).sum())
has = d.context != ''
print('context present by category')
print(pd.crosstab(d.category, has))

# ---------------------------------------------------------------- 2.4 encoding damage
print('== 2.4 encoding')
moj = re.compile('Ã[\x80-\xbf]|â€|â[\x80-\x9f]|Â[\x80-\xbf]')


def ctrl(s):
    return sum(1 for ch in s if unicodedata.category(ch) == 'Cc' and ch not in '\n\t\r')


for c in F:
    s = d[c]
    print(c, 'mojibake', s.str.contains(moj).sum(), 'U+FFFD', s.str.contains('�').sum(),
          'control chars', (s.map(ctrl) > 0).sum(), 'zero-width', s.str.contains('[​‌‍﻿]').sum(),
          'no-break space', s.str.contains('\xa0').sum(), 'non-ASCII', s.map(lambda x: any(ord(ch) > 127 for ch in x)).sum())
print('U+FFFD rows by category', d[d.context.str.contains('�') | d.response.str.contains('�')].category.value_counts().to_dict())
for c in F:
    s = d[c][d[c] != '']
    print(c, 'n', len(s), 'unbalanced ()', (s.str.count(r'\(') != s.str.count(r'\)')).sum(),
          'unbalanced []', (s.str.count(r'\[') != s.str.count(r'\]')).sum(), 'odd "', (s.str.count('"') % 2 == 1).sum())
r = d.response
up = r.str.count(r'\(') != r.str.count(r'\)')
print('response unbalanced () with more ")"', (r.str.count(r'\)') > r.str.count(r'\(')).sum(),
      'of which list markers like "1)"', (up & r.str.contains(r'(?m)^\s*\w{1,2}\)')).sum())
oq = r.str.count('"') % 2 == 1
print('response odd quotes with digit" (inches)', (oq & r.str.contains(r'\d"')).sum())
num = r'\[\d+\]'
print('numeric citation markers like [42]: context', d.context.str.count(num).sum(), 'response', d.response.str.count(num).sum())
tags = (r'\[(?:citation needed|note \d+|Note \d+|nb \d+|n \d+|when\?|failed verification|better source needed|'
        r'page needed|clarification needed|according to whom\?|who\?|dubious[^\]]*|by whom\?|year needed|'
        r'original research\?|not in citation given|full citation needed|verification needed|unreliable source\?)\]')
for c in F:
    print(c, 'rows with editorial tags', d[c].str.contains(tags).sum(), 'tags', d[c].str.count(tags).sum())
print('[citation needed] in context', d.context.str.count(r'\[citation needed\]').sum())
print('editorial-tag rows by category', d[d.context.str.contains(tags)].category.value_counts().to_dict())
mm = pd.concat([ipc.open_stream(open(f, 'rb')).read_all().to_pandas()
                for f in sorted(glob.glob(D + 'mmlu_redux/*.arrow'))])
pr = mm.potential_reason.dropna()
mb = pr[pr.str.contains('â[\x80-\x9f]')]
fixed = 0
for s in mb:
    try:
        t = s.encode('latin-1').decode('utf-8')
        fixed += not any('\x80' <= ch <= '\x9f' for ch in t)
    except UnicodeError:
        pass
print('MMLU-Redux potential_reason non-empty', len(pr), 'with mojibake', len(mb), 'repaired by latin-1 round trip', fixed)

# ---------------------------------------------------------------- 2.5 length
print('== 2.5 length (cl100k_base)')
for c in F:
    d[c + '_ch'] = d[c].str.len()
    d[c + '_tok'] = [len(x) for x in enc.encode_ordinary_batch(d[c].tolist())]
for c in F:
    nz = d[c] != ''
    t, ch = d.loc[nz, c + '_tok'], d.loc[nz, c + '_ch']
    print(f'{c:12s} rows {nz.sum():6d} chars median {ch.median():6.0f} max {ch.max():6d} | tokens median {t.median():5.0f}'
          f' p95 {t.quantile(.95):6.1f} max {t.max():5d} sum {t.sum():9d} | tokens per char {t.sum() / ch.sum():.4f}')
allc = sum(d[c + '_ch'].sum() for c in F); allt = sum(d[c + '_tok'].sum() for c in F)
print('all fields: chars per token', round(allc / allt, 3), 'tokens per char', round(allt / allc, 4))
d['tok'] = d[[c + '_tok' for c in F]].sum(axis=1)
for L in [512, 1024, 2048, 4096]:
    print('rows over', L, (d.tok > L).sum())
print(d.groupby('category')[['instruction_tok', 'context_tok', 'response_tok', 'tok']].median())
print('response tokens by category')
print(d.groupby('category').response_tok.describe()[['50%', '75%', 'max']])
print('instructions over 200 tokens', (d.instruction_tok > 200).sum(),
      d[d.instruction_tok > 200].category.value_counts().to_dict())

# ---------------------------------------------------------------- 2.6 truncation and too-short
print('== 2.6 truncation')
print('responses of 1 or 2 tokens', (d.response_tok <= 2).sum(), d[d.response_tok <= 2].category.value_counts().to_dict())
print('most common 1-2 token responses', d[d.response_tok <= 2].response.value_counts().head(3).to_dict())
end = d.response.str.rstrip()
term = end.str[-1].isin(list('.!?"\')]’”:;*'))
lng = d.response_tok >= 50
print('responses >= 50 tokens', lng.sum(), 'without terminal punctuation', (lng & ~term).sum())
cut = lng & end.str.contains(r'(?:,|\b(?:and|the|of|to|a|in|In|with|for|or)\b)$')
print('long responses ending in a comma or function word', cut.sum())
for t in end[cut]:
    print('   ...', repr(t[-40:]))
s = d[d.category == 'summarization']
print('summaries longer than their context', (s.response_tok > s.context_tok).sum(), 'of', len(s))

print('instructions of 3 tokens or fewer', (d.instruction_tok <= 3).sum())
ph = d.instruction.str.strip().str.lower().str.fullmatch(r'(test|tesrt)( from \w+)?')
print('placeholder instructions (test, tesrt, test from <name>)', ph.sum(), 'row ids', d.index[ph].tolist(),
      'response tokens', d.response_tok[ph].tolist())
ctx = d[d.context != '']
short_ctx = ctx[ctx.context_tok <= 10]
print('contexts of 10 tokens or fewer', len(short_ctx), 'row ids', short_ctx.index.tolist())
print('  of which end in "?" (a question, not a passage)', short_ctx.context.str.strip().str.endswith('?').sum(),
      '| exactly "n/a"', (short_ctx.context.str.strip().str.lower() == 'n/a').sum())
low = ctx[ctx.context.str.match(r'^[a-z]')]
print('contexts starting with a lowercase letter', len(low), 'row ids', low.index.tolist())
# Read by eye (recorded, not computed): 9 of these 18 begin mid-word or mid-sentence
# (rows 138, 3938, 7574, 7809, 9136, 9820, 10886, 11025, 14339), one is "n/a" (12565),
# and 8 begin with a name written in lowercase (a command, a product, a poem's first line).
print('hand-read: 9 of 18 lowercase starts are cut at the start; rows 3938 and 7809 share one passage:',
      d.context[3938] == d.context[7809])

# ---------------------------------------------------------------- 2.7 language
print('== 2.7 language (lingua, all languages)')
cache = D + 'cache_ch02_lang.pkl'
if os.path.exists(cache):
    L = pickle.load(open(cache, 'rb'))
else:
    from lingua import LanguageDetectorBuilder, Language
    det = LanguageDetectorBuilder.from_all_languages().build()
    L = {}
    for c in ['instruction', 'response']:
        langs = det.detect_languages_in_parallel_of(d[c].tolist())
        L[c] = [l.name if l is not None else None for l in langs]
        L[c + '_en'] = det.compute_language_confidence_in_parallel(d[c].tolist(), Language.ENGLISH)
    pickle.dump(L, open(cache, 'wb'))
bins = [0, 3, 5, 10, 20, 50, 100000]
labels = ['1-3', '4-5', '6-10', '11-20', '21-50', '51+']
rates = {}
for c in ['instruction', 'response']:
    d[c + '_lang'] = L[c]
    ne = d[c + '_lang'] != 'ENGLISH'
    print(c, 'not English', ne.sum(), f'{ne.mean():.2%}', 'no language returned', d[c + '_lang'].isna().sum())
    print('  labeled with another language', int((ne & d[c + '_lang'].notna()).sum()))
    print('  top languages', d.loc[ne, c + '_lang'].value_counts().head(6).to_dict())
    b = pd.cut(d[c + '_tok'], bins, labels=labels)
    g = d.groupby(b, observed=True)[c + '_lang'].agg(n='size', flag=lambda x: (x != 'ENGLISH').mean())
    print(g.round(4))
    rates[c] = g
fi, fr = d.instruction_lang != 'ENGLISH', d.response_lang != 'ENGLISH'
print('rows with either field flagged', (fi | fr).sum())
both = (d.instruction_lang != 'ENGLISH') & (d.response_lang == d.instruction_lang)
print('both fields flagged with the same language', both.sum())
samp_i = d[d.instruction_lang != 'ENGLISH'].sample(50, random_state=0)
print('hand-check sample A: 50 flagged instructions, row ids', sorted(samp_i.index.tolist()))
lr = d[(d.response_lang != 'ENGLISH') & (d.response_tok >= 20)]
print('flagged responses of 20+ tokens', len(lr))
samp_r = lr.sample(50, random_state=0)
print('hand-check sample B: 50 flagged responses of 20+ tokens, row ids', sorted(samp_r.index.tolist()))
# Result of reading the samples by eye (recorded, not computed):
#   sample A: 1 of 50 instructions is not English (a French question);
#   sample B: 0 of 50 responses is not English (lists of names, places, codes);
#   the 74 rows flagged in both fields: 3 are not English (two French, one Dutch;
#   rows 4333, 6113 and 6936).
print('hand-check result: A 1/50, B 0/50, both-flagged 3/74 (read by eye)')

from lingua import LanguageDetectorBuilder, Language as Lg
det7 = LanguageDetectorBuilder.from_languages(Lg.ENGLISH, Lg.FRENCH, Lg.GERMAN, Lg.SPANISH, Lg.ITALIAN,
                                              Lg.DUTCH, Lg.PORTUGUESE).build()
l7 = pd.Series([l.name if l else None for l in det7.detect_languages_in_parallel_of(d.instruction.tolist())])
print('seven-language detector: instructions flagged', (l7 != 'ENGLISH').sum())
s7 = d.instruction[(l7 != 'ENGLISH').values].sample(50, random_state=0)
print('  hand-check sample C row ids', sorted(s7.index.tolist()))
print('  hand-check result: C 0/50 not English (read by eye)')

# ---------------------------------------------------------------- 2.8 URLs and markup
print('== 2.8 URLs and markup')
for c in F:
    s = d[c]
    print(c, 'URL', s.str.contains(r'https?://|www\.', case=False).sum(),
          'HTML tag', s.str.contains(r'</?[a-zA-Z][a-zA-Z0-9]*[^<>]{0,40}>').sum(),
          'HTML entity', s.str.contains(r'&(?:amp|quot|lt|gt|nbsp|#\d+);').sum(),
          'markdown bullet line', s.str.contains(r'(?m)^\s*[-*] ').sum(),
          'code fence', s.str.contains('```').sum(), 'has newline', s.str.contains('\n').sum())
print('instructions that are only a URL', d.instruction.str.fullmatch(r'\s*https?://\S+\s*').sum())

# ---------------------------------------------------------------- figures
apply()
fig, ax = new_fig(h=4.8)
order = d.groupby('category').response_tok.median().sort_values().index
ctxcats = ['closed_qa', 'information_extraction', 'summarization']
data = [d.loc[d.category == c, 'response_tok'].clip(lower=1) for c in order]
bp = ax.boxplot(data, orientation='horizontal', whis=(5, 95), showfliers=False, widths=0.55, patch_artist=True,
                medianprops=dict(color='white', lw=2))
for patch, c in zip(bp['boxes'], order):
    patch.set_facecolor(ORANGE if c in ctxcats else BLUE); patch.set_edgecolor('none')
for k in ['whiskers', 'caps']:
    for l in bp[k]:
        l.set_color(GREY)
ax.set_yticks(range(1, len(order) + 1)); ax.set_yticklabels([c.replace('_', ' ') for c in order])
ax.set_xscale('log'); ax.set_xlabel('response length, cl100k tokens (log)')
ax.set_xticks([1, 3, 10, 30, 100, 300, 1000]); ax.set_xticklabels(['1', '3', '10', '30', '100', '300', '1000'])
for i, c in enumerate(order, start=1):
    m = d.loc[d.category == c, 'response_tok'].median()
    ax.text(1500, i, f'median {m:.0f}', va='center', fontsize=9, color='#333')
ax.set_xlim(0.8, 6000)
ax.grid(axis='y', visible=False)
ax.set_ylim(0.4, 9.0)
ax.text(0.9, 8.68, 'orange: rows with a context passage', ha='left', va='center', fontsize=9, color=ORANGE)
finish(fig, ax, title='Creative writing runs six times longer than closed QA',
       subtitle='Dolly 15k · box: middle half · whiskers: 5th to 95th percentile', path=IMG + 'ch02_fig_01.png')

apply()
fig, ax = new_fig(h=4.4)
x = np.arange(len(labels))
ax.plot(x, rates['instruction']['flag'] * 100, marker='o', color=BLUE, label='instructions')
ax.plot(x, rates['response']['flag'] * 100, marker='o', color=GREEN, label='responses')
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_xlabel('text length, cl100k tokens')
ax.set_ylabel('flagged as not English, %'); ax.set_ylim(0, 80)
ax.legend(loc='upper right')
ax.text(5, 45, 'by hand: 1 of 50 flagged\ninstructions and 0 of 50 flagged\nresponses were not English',
        ha='right', fontsize=9, color=ORANGE)
finish(fig, ax, title='Short texts fool the language detector',
       subtitle='Dolly 15k · share flagged as not English by lingua, by length', path=IMG + 'ch02_fig_02.png')


def box(ax, x, y, w, h, text, fc, tc, ec='none', fs=9.3):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle='round,pad=0.3,rounding_size=1.2',
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y, text, ha='center', va='center', color=tc, fontsize=fs, linespacing=1.3)


def arrow(ax, a, b, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=12, color=GREY, lw=1.3, **kw))


apply()
fig, ax = new_fig(h=5.6)
ax.axis('off'); ax.grid(False); ax.set_xlim(0, 100)
qs = ['Fails to parse, or a field\nits category needs is empty?',
      'Encoding damage, stray\ncharacters or markup?',
      'Too long for the context\nwindow, or cut off?',
      'Detector says another\nlanguage?']
leaves = ['Repair the export or drop the row;\nask the owner (2.3)',
          'Repair if the round trip is clean,\nelse drop; strip tags (2.4, 2.8)',
          'Split or drop, never cut silently;\nread suspected cuts (2.5, 2.6)',
          'Hand-check a sample before\ndropping anything (2.7)']
qx, qw, qh, lx, lw = 1, 40, 13, 54, 45
ys = [86 - i * 21 for i in range(len(qs))]
for i, (q, leaf) in enumerate(zip(qs, leaves)):
    y = ys[i]
    box(ax, qx, y, qw, qh, q, 'white', '#1b1b1b', ec=BLUE)
    box(ax, lx, y, lw, qh, leaf, ORANGE if i == 3 else BLUE, 'white')
    arrow(ax, (qx + qw + 0.8, y), (lx - 0.8, y))
    ax.text((qx + qw + lx) / 2, y + 1.6, 'yes', ha='center', va='bottom', fontsize=9, color=GREY)
    if i < len(qs) - 1:
        arrow(ax, (qx + qw / 2, y - qh / 2 - 0.8), (qx + qw / 2, ys[i + 1] + qh / 2 + 0.8))
        ax.text(qx + qw / 2 + 1.2, (y + ys[i + 1]) / 2, 'no', fontsize=9, color=GREY, va='center')
y = ys[-1] - 21
arrow(ax, (qx + qw / 2, ys[-1] - qh / 2 - 0.8), (lx - 0.8, y), connectionstyle='angle,angleA=-90,angleB=180,rad=0')
ax.text(qx + qw / 2 + 1.2, y + 4, 'no', fontsize=9, color=GREY)
box(ax, lx, y, lw, qh, 'Keep the row; next, exact and\nnear duplicates (Chapter 3)', GREEN, 'white')
ax.set_ylim(y - 9, 96)
finish(fig, ax, title='Four questions sort a text record',
       subtitle='A quality-triage tree for text rows · orange: the leaf that needs a reading', path=IMG + 'ch02_fig_03.png')
print('figures written')
