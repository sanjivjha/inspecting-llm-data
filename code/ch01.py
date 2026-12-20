"""Chapter 1. Which data do you hold?
Companion code for 'Inspecting LLM Data: What Did the Model Read?'. Recomputes every number in
Chapter 1 and redraws Figures 1.1 to 1.4. Token counts use tiktoken
cl100k_base throughout. Data: the six datasets in data/ (see Chapter 1)."""
import os
ROOT = os.environ.get('LLMEDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, glob, gzip, json, hashlib, platform
import numpy as np
import pandas as pd
import pyarrow.ipc as ipc
import tiktoken
import matplotlib
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN

D = os.path.join(ROOT, 'data', '')
IMG = os.path.join(ROOT, 'images', '')
enc = tiktoken.get_encoding('cl100k_base')


def ntok(texts):
    return np.array([len(x) for x in enc.encode_ordinary_batch(list(texts))])


# ---------------------------------------------------------------- load all six (1.1, 1.6)
dolly = pd.read_json(D + 'dolly.jsonl', lines=True)
c4 = [json.loads(l) for l in gzip.open(D + 'c4_val_00.json.gz', 'rt', encoding='utf-8')]
gtr = pd.read_parquet(D + 'gsm8k_train.parquet')
gte = pd.read_parquet(D + 'gsm8k_test.parquet')
mm = pd.concat([ipc.open_stream(open(f, 'rb')).read_all().to_pandas()
                .assign(subject=os.path.basename(f)[:-6])
                for f in sorted(glob.glob(D + 'mmlu_redux/*.arrow'))])
uf = pd.read_parquet(D + 'uf_test_prefs.parquet')
mth = pd.read_parquet(D + 'mtb_human.parquet')
mtg = pd.read_parquet(D + 'mtb_gpt4_pair.parquet')

print('== columns (1.1)')
print('dolly', list(dolly.columns))
print('c4', list(c4[0].keys()))
print('gsm8k', list(gtr.columns))
print('mmlu-redux', [c for c in mm.columns if c != 'subject'])
print('ultrafeedback', list(uf.columns))
print('mt-bench', list(mth.columns))

# ---------------------------------------------------------------- inventory (1.6)
inv = []
t = ntok(dolly.instruction) + ntok(dolly.context) + ntok(dolly.response)
inv.append(('Dolly 15k', 'Fine-tuning set', len(dolly), 'CC BY-SA 3.0', t))
t = ntok([d['text'] for d in c4])
inv.append(('C4 en, validation shard 0', 'Pretraining sample', len(c4), 'ODC-BY', t))
g = pd.concat([gtr, gte])
t = ntok(g.question) + ntok(g.answer)
inv.append(('GSM8K train + test', 'Eval set', len(g), 'MIT', t))
t = ntok(mm.question) + ntok(mm.choices.map(lambda c: '\n'.join(c)))
inv.append(('MMLU-Redux 2.0', 'Eval set', len(mm), 'CC BY 4.0', t))
lastc = uf.chosen.map(lambda m: m[-1]['content'])
lastr = uf.rejected.map(lambda m: m[-1]['content'])
t = ntok(uf.prompt) + ntok(lastc) + ntok(lastr)
inv.append(('UltraFeedback test_prefs', 'Preference set', len(uf), 'MIT', t))
for name, m in [('MT-Bench human', mth), ('MT-Bench GPT-4 pair', mtg)]:
    txt = (m.conversation_a.map(lambda c: ' '.join(x['content'] for x in c)) + ' ' +
           m.conversation_b.map(lambda c: ' '.join(x['content'] for x in c)))
    inv.append((name, 'Output log with judgments', len(m), 'CC BY 4.0', ntok(txt)))
print('== inventory, cl100k_base tokens (1.6)')
for n, k, r, lic, t in inv:
    print(f'{n:28s} {k:26s} rows {r:6,d}  {lic:13s} tokens {t.sum():12,d}  median/row {np.median(t):7.1f}')
print('gsm8k train rows', len(gtr), 'test rows', len(gte), 'test share', round(len(gte) / len(g), 4))
print('gsm8k train tokens', (ntok(gtr.question) + ntok(gtr.answer)).sum(),
      'test tokens', (ntok(gte.question) + ntok(gte.answer)).sum())
print('mmlu-redux subjects', mm.subject.nunique(), 'rows per subject', mm.groupby('subject').size().unique())
print('ultrafeedback messages per chosen', uf.chosen.map(len).value_counts().to_dict())
for name, m in [('human', mth), ('gpt4', mtg)]:
    keys = set(zip(m.question_id, m.model_a)) | set(zip(m.question_id, m.model_b))
    print('mt-bench', name, 'questions', m.question_id.nunique(), 'judges', m.judge.nunique(),
          'models', len(set(m.model_a) | set(m.model_b)), 'distinct (question, model) answers', len(keys))
print('c4 en validation, 8 shards x shard rows =', 8 * len(c4))

# ---------------------------------------------------------------- first pass on Dolly (1.7)
F = ['instruction', 'context', 'response']
for c in F:
    dolly[c + '_tok'] = ntok(dolly[c])
dolly['tok'] = dolly[[c + '_tok' for c in F]].sum(axis=1)
print('== Dolly first pass (1.7)')
print('rows', len(dolly), 'categories', dolly.category.nunique())
print(dolly.category.value_counts().to_dict())
has = dolly.context != ''
print('rows with context', has.sum(), round(has.mean(), 4))
print('context present by category', pd.crosstab(dolly.category, has).to_dict())
print('closed_qa share', round((dolly.category == 'closed_qa').mean(), 4))
print('tokens total', dolly.tok.sum(), 'by field', {c: int(dolly[c + '_tok'].sum()) for c in F})
print('response share of tokens', round(dolly.response_tok.sum() / dolly.tok.sum(), 4))
print('median tokens per row', dolly.tok.median(), 'p99', dolly.tok.quantile(.99), 'max', dolly.tok.max())
for L in [512, 1024, 2048, 4096]:
    print('rows over', L, 'tokens', (dolly.tok > L).sum())
cat = dolly.groupby('category').agg(rows=('tok', 'size'), tokens=('tok', 'sum'), median=('tok', 'median'))
cat['token_share'] = (cat.tokens / cat.tokens.sum()).round(3)
print(cat.sort_values('rows', ascending=False))
ctxcats = ['closed_qa', 'information_extraction', 'summarization']
print('token share of the three context categories', round(cat.loc[ctxcats, 'tokens'].sum() / cat.tokens.sum(), 3))
qa = ['open_qa', 'general_qa', 'closed_qa']
print('rows in open_qa + general_qa', cat.loc[['open_qa', 'general_qa'], 'rows'].sum(),
      round(cat.loc[['open_qa', 'general_qa'], 'rows'].sum() / len(dolly), 4))

# ---------------------------------------------------------------- reproducibility (1.8)
print('== fingerprints (1.8)')
for f in ['dolly.jsonl', 'c4_val_00.json.gz', 'gsm8k_train.parquet', 'gsm8k_test.parquet',
          'uf_test_prefs.parquet', 'mtb_human.parquet', 'mtb_gpt4_pair.parquet']:
    print(f, hashlib.sha256(open(D + f, 'rb').read()).hexdigest()[:16])
print('python', platform.python_version(), 'pandas', pd.__version__, 'numpy', np.__version__,
      'tiktoken', tiktoken.__version__, 'matplotlib', matplotlib.__version__)
try:
    e2 = tiktoken.get_encoding('o200k_base')
    allt = dolly.instruction.tolist() + dolly.context.tolist() + dolly.response.tolist()
    b = sum(len(x) for x in e2.encode_ordinary_batch(allt))
    print('dolly o200k_base tokens', b, 'ratio to cl100k', round(b / dolly.tok.sum(), 4))
except Exception as e:  # o200k_base needs a one-time download
    print('o200k_base not available:', type(e).__name__)

# ---------------------------------------------------------------- figures
def box(ax, x, y, w, h, text, fc, tc, ec='none', fs=9.3):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle='round,pad=0.3,rounding_size=1.2',
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y, text, ha='center', va='center', color=tc, fontsize=fs, linespacing=1.3)


def arrow(ax, a, b, col=GREY, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=12, color=col, lw=1.3, **kw))


# Figure 1.1: the stage map
apply()
fig, ax = new_fig(h=5.2)
ax.axis('off'); ax.grid(False); ax.set_xlim(-3, 100); ax.set_ylim(0, 100)
stages = [('0 Question', 'Ch 1', 'Which data, and\nwhich decision?'),
          ('1 Provenance', 'Ch 2', 'Where from, which\nlicense, who wrote it?'),
          ('2 Quality', 'Ch 2, 3', 'Valid, unique,\nwithin length?'),
          ('3 Shape', 'Ch 4, 5, 8', 'Tokens, languages, topics,\nlabels, outputs?'),
          ('4 Fitness', 'Ch 5, 6, 7', 'Contamination, sensitive\ncontent, label trust?'),
          ('5 Decide', 'Ch 8', 'Go, fix, collect\nmore or stop?')]
xs = [2, 35, 68]; ys = [72, 28]; w, h = 30, 30
for i, (name, ch, q) in enumerate(stages):
    x, y = xs[i % 3], ys[i // 3]
    fc = ORANGE if i == 5 else BLUE
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle='round,pad=0.3,rounding_size=1.5', fc=fc, ec='none'))
    ax.text(x + w / 2, y + 9, name, ha='center', va='center', color='white', fontsize=11.5, fontweight='bold')
    ax.text(x + w / 2, y + 3.5, ch, ha='center', va='center', color='white', fontsize=9.5)
    ax.text(x + w / 2, y - 6, q, ha='center', va='center', color='white', fontsize=9.3, style='italic', linespacing=1.25)
for i in range(2):
    arrow(ax, (xs[i] + w + 0.6, ys[0]), (xs[i + 1] - 0.6, ys[0]))
    arrow(ax, (xs[i] + w + 0.6, ys[1]), (xs[i + 1] - 0.6, ys[1]))
ax.plot([xs[2] + w / 2, xs[2] + w / 2, xs[0] + w / 2, xs[0] + w / 2],
        [ys[0] - h / 2 - 0.6, 50, 50, ys[1] + h / 2 + 4], color=GREY, lw=1.3)
arrow(ax, (xs[0] + w / 2, ys[1] + h / 2 + 4.5), (xs[0] + w / 2, ys[1] + h / 2 + 0.6))
# green return path: Decide back to Question, under the bottom row and up the left edge
gx = [xs[2] + w / 2, xs[2] + w / 2, -1.5, -1.5]
gy = [ys[1] - h / 2 - 0.6, 6, 6, ys[0]]
ax.plot(gx, gy, color=GREEN, lw=1.3, clip_on=False)
arrow(ax, (-1.5, ys[0]), (xs[0] - 0.6, ys[0]), col=GREEN)
ax.text(50, 3.2, 'a finding at any gate can send the work back to the question', ha='center',
        va='top', fontsize=9, color=GREEN)
ax.set_ylim(-2, 100)
finish(fig, ax, title='Six stages, each closed by a gate record',
       subtitle='The stage map for LLM data · the italic line is the gate question', path=IMG + 'ch01_fig_01.png')

# Figure 1.2: which data do you hold -> which checks
def draw_tree(questions, right_words, leaves, last_leaf, path, title, subtitle, hi=None):
    apply()
    fig, ax = new_fig(h=5.6)
    ax.axis('off'); ax.grid(False); ax.set_xlim(0, 100)
    n = len(questions); qx, qw, qh, lx, lw = 1, 40, 13, 54, 45
    ys = [86 - i * 21 for i in range(n)]
    other = {'yes': 'no', 'no': 'yes'}
    for i, (q, word, leaf) in enumerate(zip(questions, right_words, leaves)):
        y = ys[i]
        box(ax, qx, y, qw, qh, q, 'white', '#1b1b1b', ec=BLUE)
        box(ax, lx, y, lw, qh, leaf, ORANGE if hi == i else BLUE, 'white')
        arrow(ax, (qx + qw + 0.8, y), (lx - 0.8, y))
        ax.text((qx + qw + lx) / 2, y + 1.6, word, ha='center', va='bottom', fontsize=9, color=GREY)
        if i < n - 1:
            arrow(ax, (qx + qw / 2, y - qh / 2 - 0.8), (qx + qw / 2, ys[i + 1] + qh / 2 + 0.8))
            ax.text(qx + qw / 2 + 1.2, (y + ys[i + 1]) / 2, other[word], fontsize=9, color=GREY, va='center')
    y = ys[-1] - 21
    arrow(ax, (qx + qw / 2, ys[-1] - qh / 2 - 0.8), (lx - 0.8, y),
          connectionstyle='angle,angleA=-90,angleB=180,rad=0')
    ax.text(qx + qw / 2 + 1.2, y + 4, other[right_words[-1]], fontsize=9, color=GREY)
    box(ax, lx, y, lw, qh, last_leaf, ORANGE if hi == n else BLUE, 'white')
    ax.set_ylim(y - 9, 96)
    finish(fig, ax, title=title, subtitle=subtitle, path=path)


draw_tree(['Rows are whole documents,\nwith no prompt or label?',
           'One prompt, one target\nresponse per row?',
           'Two or more responses\nper prompt, one preferred?',
           'Questions with reference\nanswers, used to score?'],
          ['yes', 'yes', 'yes', 'yes'],
          ['Pretraining sample or RAG corpus:\nsources, duplicates, quality signals,\nPII, retrieval (Ch 2, 3, 4, 6, 7)',
           'Fine-tuning set: validity, length,\nduplicates, balance, overlap\nwith evals, PII (Ch 2, 3, 5, 6, 7)',
           'Preference set: length bias,\nscore margins, ties\n(Ch 5, 7)',
           'Eval set: answer errors,\ncontamination, coverage\n(Ch 5, 6)'],
          'Model outputs and judgments:\nslices, judge agreement,\nerror bars (Ch 8)',
          IMG + 'ch01_fig_02.png', title='The kind of data decides the checks',
          subtitle='Which data do you hold? · orange is the path of the running example, Dolly', hi=1)

# Figure 1.3: inventory
apply()
fig, axs = new_fig(1, 2, h=4.4)
names = ['C4 shard', 'MT-Bench human', 'Dolly', 'MT-Bench GPT-4', 'GSM8K', 'UltraFeedback', 'MMLU-Redux']
order = [1, 5, 0, 6, 2, 4, 3]
tot = [inv[i][4].sum() / 1e6 for i in order]
med = [np.median(inv[i][4]) for i in order]
cols = [ORANGE if names[k] == 'Dolly' else BLUE for k in range(len(names))]
yy = np.arange(len(names))[::-1]
axs[0].barh(yy, tot, color=cols, height=0.62)
axs[0].set_yticks(yy); axs[0].set_yticklabels(names)
axs[0].set_xscale('log'); axs[0].set_xlim(0.2, 60); axs[0].set_xlabel('cl100k tokens, millions (log)')
axs[0].set_xticks([0.3, 1, 3, 10, 30]); axs[0].set_xticklabels(['0.3', '1', '3', '10', '30'])
axs[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
for y_, v in zip(yy, tot):
    axs[0].text(v * 1.08, y_, f'{v:.2f}' if v < 10 else f'{v:.1f}', va='center', fontsize=9, color='#333')
axs[1].barh(yy, med, color=cols, height=0.62)
axs[1].set_yticks(yy); axs[1].set_yticklabels([])
axs[1].set_xlim(0, 1050); axs[1].set_xlabel('median tokens per row')
for y_, v in zip(yy, med):
    axs[1].text(v + 15, y_, f'{v:.0f}', va='center', fontsize=9, color='#333')
for a in axs: a.grid(axis='y', visible=False)
finish(fig, axs, title='One corpus shard outweighs the rest; Dolly is small',
       subtitle='The book\'s seven files · total and median cl100k_base tokens', path=IMG + 'ch01_fig_03.png')

# Figure 1.4: Dolly categories
apply()
fig, axs = new_fig(1, 2, h=4.4)
c2 = cat.sort_values('rows')
cols = [ORANGE if c in ctxcats else BLUE for c in c2.index]
labels = [c.replace('_', ' ') for c in c2.index]
axs[0].barh(labels, c2.rows, color=cols, height=0.62)
axs[0].set_xlabel('rows'); axs[0].set_xlim(0, 4400)
for i, v in enumerate(c2.rows):
    axs[0].text(v + 40, i, f'{v:,}', va='center', fontsize=9, color='#333')
axs[1].barh(range(len(c2)), c2.tokens / 1000, color=cols, height=0.62)
axs[1].set_yticks(range(len(c2))); axs[1].set_yticklabels([])
axs[1].set_xlabel('cl100k tokens, thousands'); axs[1].set_xlim(0, 640)
for i, v in enumerate(c2.tokens / 1000):
    axs[1].text(v + 6, i, f'{v:.0f}', va='center', fontsize=9, color='#333')
for a in axs: a.grid(axis='y', visible=False)
axs[1].text(635, 5, 'orange: has a context', ha='right', va='center', fontsize=9, color=ORANGE)
finish(fig, axs, title='Context rows are 30% of Dolly but 60% of its tokens',
       subtitle='Dolly 15k · rows and cl100k_base tokens by category', path=IMG + 'ch01_fig_04.png')
print('figures written')
