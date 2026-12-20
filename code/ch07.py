"""Chapter 7. Sensitive content.
Companion code for 'Inspecting LLM Data: What Did the Model Read?'. Recomputes every number in
Chapter 7 and redraws Figures 7.1 to 7.4.
Data: C4 English validation shard 0 (c4_val_00.json.gz), databricks-dolly-15k
(dolly.jsonl), UltraFeedback binarized test_prefs (uf_test_prefs.parquet), and
the English word list that C4 used (LDNOOBW, CC BY 4.0, pinned commit
25e679f03d96baa721cde20db9944649e8d0a844), cached as
data/cache_ch07_ldnoobw_en.txt and downloaded if missing.
Privacy: this script prints counts, rates and masked strings only. It never
prints an address, a number or a list entry in full. The hand labels below
record what a person saw when reading the sampled hits; they hold no text."""
import os
ROOT = os.environ.get('EDA_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import re
import gzip
import json
import pickle
import hashlib
import collections
import urllib.request
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.join(ROOT, 'code'))
from bookstyle import apply, new_fig, finish, BLUE, GREY, ORANGE, GREEN, LIGHT

DATA = os.path.join(ROOT, 'data', '')
IMG = os.path.join(ROOT, 'images', '')
LIST_URL = ('https://raw.githubusercontent.com/LDNOOBW/'
            'List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/'
            '25e679f03d96baa721cde20db9944649e8d0a844/en')

# ---------------------------------------------------------------- load
c4 = []
with gzip.open(DATA + 'c4_val_00.json.gz', 'rt') as fh:
    for line in fh:
        r = json.loads(line)
        c4.append((r['text'], r['url']))
c4_text = [t for t, _ in c4]
c4_site = [u.split('/')[2].lower() for _, u in c4]
dl = pd.read_json(DATA + 'dolly.jsonl', lines=True)
dl_text = (dl.instruction + '\n' + dl.context + '\n' + dl.response).tolist()
uf = pd.read_parquet(DATA + 'uf_test_prefs.parquet')
uf['chosen_t'] = [c[-1]['content'] for c in uf.chosen]
uf['rejected_t'] = [c[-1]['content'] for c in uf.rejected]
uf_text = (uf.prompt + '\n' + uf.chosen_t + '\n' + uf.rejected_t).tolist()
SETS = [('C4 shard', c4_text), ('Dolly', dl_text), ('UltraFeedback', uf_text)]
print('records: C4', len(c4_text), '| Dolly', len(dl_text), '| UltraFeedback', len(uf_text))

# ---------------------------------------------------------------- 7.2 patterns
P = {
    'email': re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'),
    'phone': re.compile(r'(?<![\w.])(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]\d{4}(?![\w])'
                        r'|(?<![\w+])\+\d{1,3}[ .-]?\d{1,4}(?:[ .-]\d{2,4}){2,4}(?![\w])'),
    'ipv4': re.compile(r'(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}'
                       r'(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\w.])'),
    'url_query': re.compile(r'https?://[^\s?]+\?[^\s]*='),
    'card_like': re.compile(r'(?<![\w-])\d(?:[ -]?\d){12,18}(?![\w-])'),
}


def luhn(s):
    d = [int(c) for c in s if c.isdigit()][::-1]
    return sum(x if i % 2 == 0 else (x * 2 - 9 if x * 2 > 9 else x * 2) for i, x in enumerate(d)) % 10 == 0


def scan(texts):
    rec = []
    for i, t in enumerate(texts):
        for k, p in P.items():
            for mt in p.finditer(t):
                rec.append((i, k, mt.group(), mt.start()))
    return pd.DataFrame(rec, columns=['doc', 'type', 'm', 'pos'])


cache = DATA + 'cache_ch07_pii.pkl'
if os.path.exists(cache):
    out = pickle.load(open(cache, 'rb'))
else:
    out = {'c4': scan(c4_text), 'dolly': scan(dl_text), 'uf': scan(uf_text)}
    pickle.dump(out, open(cache, 'wb'))
per1000 = {}
for key, (name, T) in zip(['c4', 'dolly', 'uf'], SETS):
    R = out[key]
    g = R.groupby('type').agg(hits=('m', 'size'), records=('doc', 'nunique'), distinct=('m', 'nunique'))
    g['per_1000_records'] = (g.records / len(T) * 1000).round(2)
    per1000[name] = g.per_1000_records
    print(f'--- {name} ({len(T):,} records)')
    print(g.to_string())
_dp = out['dolly'][out['dolly'].type.isin(['email', 'phone'])]
print('Dolly rows with an email or phone hit (union, to mask):', _dp.doc.nunique())

# ---------------------------------------------------------------- 7.3 precision on a random sample
R = out['c4']
E = R[R.type == 'email'].copy()
ROLE = set(('info contact office support sales admin hello enquiries enquiry inquiries help service services '
            'mail webmaster editor news press media marketing team jobs careers hr admissions reservations '
            'booking bookings orders customerservice feedback events membership noreply no-reply privacy '
            'accounts billing general reception secretary').split())
FREE = set(('gmail.com yahoo.com hotmail.com outlook.com aol.com icloud.com live.com msn.com yahoo.co.uk '
            'hotmail.co.uk comcast.net ymail.com mail.com protonmail.com gmx.com btinternet.com qq.com '
            '163.com').split())
PLACE = re.compile(r'(^|\.)(example\.(com|org|net)|domain\.com|email\.com|yourdomain\.com|test\.com)$')


def email_class(m, ctx):
    loc, dom = m.lower().split('@', 1)
    if PLACE.search(dom):
        return 'placeholder'
    if re.split(r'[._+-]', loc)[0] in ROLE or loc in ROLE:
        return 'role mailbox'
    names = [w.lower() for w in re.findall(r'\b[A-Z][a-z]{2,}\b', ctx)]
    if any(n in loc for n in names) or re.fullmatch(r'[a-z]+[._][a-z]+', loc):
        return 'named person'
    if dom in FREE:
        return 'free-mail, unnamed'
    return 'other organization'


E['ctx'] = [c4_text[i][max(0, p - 80):p] for i, p in zip(E.doc, E.pos)]
E['cls'] = [email_class(m, c) for m, c in zip(E.m, E.ctx)]
print('C4 email hits by rule-based class:', E.cls.value_counts().to_dict())
SE = E.sample(40, random_state=0)
print('sample of 40, rule-based class:', SE.cls.value_counts().to_dict())
# Hand labels from reading the 40 sampled emails in context (positions in the sample):
# every one is a well-formed address in use on its page; none is a placeholder.
EMAIL_COMMENTER = [14, 22]          # free-mail addresses posted by private commenters asking for help
# Tied to a person by reading: a named or first-person individual (12), the two commenters, and one
# shared mailbox given with a named contact (position 16). Re-read independently in QC, December 2026.
EMAIL_PERSON = [9, 11, 12, 14, 16, 20, 22, 23, 24, 27, 28, 31, 34, 37, 39]
rule_person = [i for i, c in enumerate(SE.cls) if c in ('named person', 'free-mail, unnamed')]
free_pos = [i for i, x in enumerate(SE.m) if x.lower().split('@', 1)[1] in FREE]
print('email sample by hand: tied to a person', len(EMAIL_PERSON), '| organization', 40 - len(EMAIL_PERSON),
      '| of the organization hits, role mailboxes by rule',
      sum(c == 'role mailbox' for i, c in enumerate(SE.cls) if i not in EMAIL_PERSON))
print('email sample: rule says person', len(rule_person), '| rule and reading agree on',
      sum((i in rule_person) == (i in EMAIL_PERSON) for i in range(40)), 'of 40')
print('sample: free-mail addresses posted by private commenters:', len(EMAIL_COMMENTER),
      '| sample addresses on free-mail domains:', len(free_pos),
      '| of them business or association contacts:', len([i for i in free_pos if i not in EMAIL_COMMENTER]))

SP = R[R.type == 'phone'].sample(40, random_state=0)
# Hand labels from reading the 40 sampled phone hits in context (positions in the sample):
PHONE_NOT_PHONE = [0]                       # a product part number
PHONE_PERSON = [12, 15, 22, 25, 27, 30]     # tied to a named person; 15 is a people-search page for a voter
print(f'phone sample: not a phone {len(PHONE_NOT_PHONE)}, tied to a person {len(PHONE_PERSON)},'
      f' business or organization {40 - len(PHONE_NOT_PHONE) - len(PHONE_PERSON)}')

SI = R[R.type == 'ipv4'].sample(40, random_state=0)
# Hand labels: software version numbers, enzyme (EC) numbers, section and equation numbers.
IP_NOT_IP = [0, 2, 8, 11, 12, 13, 15, 18, 20, 22, 23, 25, 27, 28, 30, 35, 36, 38, 39]
print(f'IPv4 sample: real addresses {40 - len(IP_NOT_IP)}, other numbers {len(IP_NOT_IP)}')
print('IPv4 sample masked shapes:', SI.m.map(lambda s: re.sub(r'\d', '#', s)).value_counts().head(3).to_dict())

U = R[R.type == 'url_query']
full = [re.match(r'https?://\S+', c4_text[i][p:]).group() for i, p in zip(U.doc, U.pos)]
keys = [[k.lower() for k in re.findall(r'[?&]([A-Za-z_]+)=', u)] for u in full]
SENS = {'email', 'mail', 'user', 'username', 'token', 'key', 'apikey', 'api_key', 'session', 'sid',
        'sessionid', 'password', 'pwd', 'phone', 'name', 'uid', 'userid', 'auth'}
print('URL query parameter names, most common:', collections.Counter(k for ks in keys for k in ks).most_common(6))
print('URLs with a parameter named like a credential or a person:',
      sum(any(k in SENS for k in ks) for ks in keys), 'of', len(U),
      '| parameter names:', [k for ks in keys for k in ks if k in SENS])

# ---------------------------------------------------------------- 7.3b recall: patterns against a trained detector
# Gretel's synthetic_pii_finance_multilingual, English test split (Apache 2.0): documents with labeled
# personal-data spans. 100 documents (seed 0). nvidia/gliner-PII (NVIDIA Open Model License) at
# threshold 0.3, the threshold of its own evaluation, on chunks of about 600 characters; a gold span counts
# as found when a prediction of the same type overlaps it. Then 60 random C4 documents (seed 0).
# Cached in data/cache_ch07_gliner.pkl; about 10 minutes on two CPU cores.
GL = DATA + 'cache_ch07_gliner.pkl'
GOLD = {'email': 'email', 'phone_number': 'phone', 'name': 'person', 'first_name': 'person',
        'last_name': 'person', 'street_address': 'address', 'credit_card_number': 'card', 'ipv4': 'ipv4'}
GLAB = {'email': 'email', 'phone_number': 'phone', 'person': 'person',
        'street_address': 'address', 'credit_card_number': 'card', 'ipv4': 'ipv4'}
RXP = {'email': P['email'], 'phone': P['phone'], 'ipv4': P['ipv4'], 'card': P['card_like']}
if not os.path.exists(GL):
    from gliner import GLiNER
    glm = GLiNER.from_pretrained('nvidia/gliner-PII', cache_dir=DATA + 'hf_cache', map_location='cpu')

    def chunks(t, n=600):
        out_, s_ = [], 0
        while s_ < len(t):
            e_ = min(len(t), s_ + n)
            if e_ < len(t):
                k_ = t.rfind(' ', s_, e_)
                e_ = k_ if k_ > s_ else e_
            out_.append((s_, t[s_:e_])); s_ = e_
        return out_

    def gl(t):
        return [(x['start'] + o, x['end'] + o, GLAB[x['label']], x['score'], x['text'])
                for o, c in chunks(t) for x in glm.predict_entities(c, list(GLAB), threshold=0.3)]

    def rxs(t):
        return [(a.start(), a.end(), k) for k, p in RXP.items() for a in p.finditer(t)]

    gq = pd.read_parquet(DATA + 'gretel_pii_en_test.parquet')
    gidx = np.random.default_rng(0).choice(len(gq), 100, replace=False)
    rows = []
    for i in gidx:
        t = gq.generated_text.iloc[i]
        pg, pr = gl(t), rxs(t)
        for s0 in json.loads(gq.pii_spans.iloc[i]):
            if s0['label'] in GOLD:
                a, b2, k = s0['start'], s0['end'], GOLD[s0['label']]
                rows.append((int(i), k, any(k == k2 and a < e and s1 < b2 for s1, e, k2, *_ in pg),
                             any(k == k2 and a < e and s1 < b2 for s1, e, k2 in pr)))
    ci = np.random.default_rng(0).choice(len(c4_text), 60, replace=False)
    pickle.dump({'gretel_idx': gidx, 'gretel': pd.DataFrame(rows, columns=['doc', 'type', 'gliner', 'regex']),
                 'c4_idx': ci, 'c4': [(int(i), gl(c4_text[i]), rxs(c4_text[i])) for i in ci]}, open(GL, 'wb'))
glr = pickle.load(open(GL, 'rb'))
Rg = glr['gretel']
print('\n7.3b recall on', Rg.doc.nunique(), 'labeled synthetic documents, by type (share of gold spans found, spans):')
print(Rg.groupby('type')[['regex', 'gliner']].mean().round(3).join(Rg.type.value_counts()).to_string())
print('  found counts', Rg.groupby('type')[['regex', 'gliner']].sum().to_dict())
c4g = glr['c4']
per = [(i, s0, e, sc, t) for i, pg, pr in c4g for (s0, e, k, sc, t) in pg if k == 'person']
print('  C4, 60 random documents: any pattern hit in', sum(bool(pr) for _, _, pr in c4g), '| a person tag in',
      len({p[0] for p in per}), '| person tags', len(per))
psmp = sorted(np.random.default_rng(0).choice(len(per), 20, replace=False).tolist())
# Hand labels from reading the 20 sampled person tags in context (index into the tag list).
PER_NAME = [14, 58, 95, 99, 118, 120, 126, 127, 178, 193]      # names: credits, characters, authors, officials, a brand
PER_ROLE = [3, 7, 33, 50, 109, 113, 145, 157, 190, 198]        # roles and pronouns, no name
assert sorted(PER_NAME + PER_ROLE) == psmp
print('  20 person tags read: names', len(PER_NAME), '| roles or pronouns', len(PER_ROLE),
      '| at threshold 0.5 kept: names', sum(per[j][3] >= 0.5 for j in PER_NAME), 'roles', sum(per[j][3] >= 0.5 for j in PER_ROLE))
# ---------------------------------------------------------------- 7.4 card-like numbers and the Luhn check
C = R[R.type == 'card_like'].copy()
C['digits'] = C.m.str.replace(r'\D', '', regex=True)
C['luhn'] = C.m.map(luhn)
C['ctx'] = [c4_text[i][max(0, p - 60):p + len(m) + 20].lower() for i, p, m in zip(C.doc, C.pos, C.m)]
C['card_word'] = C.ctx.str.contains(r'card|visa|mastercard|amex|credit|cvv|expir')
print(f'C4 card-like strings {len(C)} in {C.doc.nunique()} documents; pass Luhn {C.luhn.sum()}'
      f' ({C.luhn.mean() * 100:.1f}%, chance for random digits 10%);'
      f' card words nearby {C.card_word.sum()}; both {(C.luhn & C.card_word).sum()}')
print('digit lengths of all card-like strings:', C.digits.str.len().value_counts().sort_index().to_dict())
# Hand labels for the 31 Luhn passes, read with digits masked (document ids in the shard). Cards: 0.
LUHN_READ = {'cells of numeric tables': [13751] * 13 + [13544],
             'ISBNs': [12339, 27798, 33596, 37526],
             'IDs in links, posts or part numbers': [14081, 35182, 35326, 35672],
             'DOIs or handles': [6013, 22795, 35015],
             'phone numbers with a country code': [7206, 12689, 27567],
             'lines of logs or memory dumps': [39980, 39980, 40726]}
assert sorted(sum(LUHN_READ.values(), [])) == sorted(C[C.luhn].doc.tolist())
print('Luhn passes by hand label:', {k: len(v) for k, v in LUHN_READ.items()})
LUHN_CARDS = 0
rng = np.random.default_rng(0)
rand = ['%016d' % x for x in rng.integers(0, 10 ** 16, 100_000, dtype=np.int64)]
print('Luhn pass rate on 100,000 random 16-digit numbers:', np.mean([luhn(s) for s in rand]).round(4))
for key, name in [('dolly', 'Dolly'), ('uf', 'UltraFeedback')]:
    Cx = out[key][out[key].type == 'card_like']
    print(f'{name} card-like {len(Cx)}, pass Luhn {Cx.m.map(luhn).sum()}')

# ---------------------------------------------------------------- 7.3b Dolly and UltraFeedback emails (read by hand)
for key, name in [('dolly', 'Dolly'), ('uf', 'UltraFeedback')]:
    Ex = out[key][out[key].type == 'email']
    print(f'{name}: email hits {len(Ex)} in {Ex.doc.nunique()} records:', sorted(Ex.doc.unique().tolist()))
print('Dolly categories of those records:', dl.category[sorted(out['dolly'][out['dolly'].type == 'email'].doc.unique())]
      .value_counts().to_dict())
# Hand labels: Dolly rows 904 (lorem-ipsum domain), 1981, 6084 (PII-masking tasks), 6270 (review in a
# classification task), 8634 (example company domain), 9362, 10265 (fiction): all inside tasks or fiction.
# UltraFeedback rows 568 and 1686 use example.com; 88 and 1279 are company support mailboxes;
# 144, 402, 858 and 1269 carry addresses of individuals, inside prompts copied from other text.
UF_EMAIL = {'placeholder': [568, 1686], 'role mailbox': [88, 1279], 'individual': [144, 402, 858, 1269]}
print('UltraFeedback email records by hand label:', {k: len(v) for k, v in UF_EMAIL.items()})

# ---------------------------------------------------------------- 7.7 exposure: how often a string repeats
for typ in ['email', 'phone']:
    T = R[R.type == typ]
    per = T.groupby('m').doc.nunique()
    T = T.assign(site=[c4_site[i] for i in T.doc])
    sites = T.groupby('m').site.nunique()
    print(f'C4 {typ}: distinct {len(per)}, in 2 or more documents {(per >= 2).sum()},'
          f' on 2 or more sites {(sites >= 2).sum()}, most documents for one string {per.max()}')

# ---------------------------------------------------------------- 7.5 the word list C4 used
path = DATA + 'cache_ch07_ldnoobw_en.txt'
if not os.path.exists(path):
    urllib.request.urlretrieve(LIST_URL, path)
raw = open(path, 'rb').read()
print('word list sha256', hashlib.sha256(raw).hexdigest())
words = [w.strip() for w in raw.decode('utf-8').splitlines() if w.strip()]
print(f'list entries {len(words)}, of them multiword {sum(" " in w for w in words)},'
      f' 4 characters or fewer {sum(len(w) <= 4 for w in words)}')
rx = re.compile(r'(?:\W|^)({})(?:\W|$)'.format('|'.join(map(re.escape, words))))
c4_whole = [i for i, t in enumerate(c4_text) if rx.search(t.lower())]
print('C4 shard documents with a whole-word match:', len(c4_whole))
cache_w = DATA + 'cache_ch07_words_c4.pkl'
if os.path.exists(cache_w):
    cw = pickle.load(open(cache_w, 'rb'))
else:
    low = [t.lower() for t in c4_text]
    sub, subdocs = collections.Counter(), set()
    for k, w in enumerate(words):
        n = 0
        for i, t in enumerate(low):
            if w in t:
                n += 1
                subdocs.add(i)
        if n:
            sub[k] = n
    cw = {'whole': c4_whole, 'sub': dict(sub), 'subdocs': sorted(subdocs)}
    pickle.dump(cw, open(cache_w, 'wb'))
c4_sub = len(cw['subdocs'])
topk = sorted(cw['sub'].items(), key=lambda x: -x[1])[:5]
print(f'C4 shard documents with a substring match: {c4_sub} ({c4_sub / len(c4_text) * 100:.1f}%);'
      f' entries that match inside some document {len(cw["sub"])};'
      f' top entries by documents (length, documents): {[(len(words[k]), v) for k, v in topk]}')
top1 = topk[0][0]
print(f'documents matched by the single most frequent entry: {topk[0][1]}'
      f' ({topk[0][1] / len(c4_text) * 100:.1f}%)')
noblock_train, en_train = 393_391_519, 364_868_892
noblock_val, en_val = 393_226, 364_608
print(f'published counts: noblocklist minus en, train {noblock_train - en_train:,}'
      f' ({(noblock_train - en_train) / noblock_train * 100:.2f}% of noblocklist),'
      f' validation {noblock_val - en_val:,} ({(noblock_val - en_val) / noblock_val * 100:.2f}%)')

# ---------------------------------------------------------------- 7.6 Dolly and UltraFeedback against the list
whole_share, sub_share = {'C4 shard': 0.0}, {'C4 shard': c4_sub / len(c4_text) * 100}
whole_share['C4 shard'] = len(c4_whole) / len(c4_text) * 100
for name, df, flds in [('Dolly', dl, ['instruction', 'context', 'response']),
                       ('UltraFeedback', uf, ['prompt', 'chosen_t', 'rejected_t'])]:
    H = pd.DataFrame({f: df[f].map(lambda t: rx.search(t.lower()) is not None) for f in flds})
    anyr = H.any(axis=1)
    joined = df[flds].astype(str).agg('\n'.join, axis=1)
    sub = joined.str.lower().map(lambda t: any(w in t for w in words))
    whole_share[name] = anyr.mean() * 100
    sub_share[name] = sub.mean() * 100
    print(f'{name}: whole-word records {anyr.sum()} ({anyr.mean() * 100:.2f}%), by field {H.sum().to_dict()};'
          f' substring records {sub.sum()} ({sub.mean() * 100:.1f}%)')
    ents = collections.Counter()
    for t in joined[anyr]:
        for m in rx.finditer(t.lower()):
            ents[m.group(1)] += 1
    print(f'  distinct list entries matched {len(ents)}; share of matches from the top 3:'
          f' {sum(v for _, v in ents.most_common(3)) / sum(ents.values()) * 100:.0f}%')
    if name == 'Dolly':
        print('  Dolly categories:', dl[anyr].category.value_counts().to_dict())
        SD = df[anyr].sample(30, random_state=0)
        # Hand labels from reading the 30 sampled rows around the matched word. Two separate readings
        # agree on 29 of 30; row 7420 (advice on talking to a teenager) was a category row in the first
        # reading and is an adult topic in the second, which is the one used here.
        DOLLY_LABELS = {
            'name, title or brand': [6931, 11182, 5012, 7122, 13439, 14965, 1085, 10938, 1162, 3371, 4287,
                                     10240, 8883],
            'male or female as a category (law, sport, medicine, rights)': [549, 2536, 8850, 5854, 4479, 13926],
            'ordinary word in another sense': [9226, 817, 7583, 13819, 13565, 13353],
            'adult topic in neutral words': [7083, 12792, 588, 7420],
            'mild slang': [4557]}
        assert sorted(sum(DOLLY_LABELS.values(), [])) == sorted(SD.index.tolist())
        print('  sample of 30 by hand label:', {k: len(v) for k, v in DOLLY_LABELS.items()})
        MARRIAGE_EQ = [549, 4479]   # rows about marriage equality, within the category row above
        print('  of them about marriage equality:', len(MARRIAGE_EQ))
    else:
        SU = df[anyr].sample(30, random_state=0)
        # Hand label: sampled rows whose prompt asks a model to classify, rate or choose between offensive
        # texts (478 and 1345 pick the completion that matches a prompt's style). Row 808, a task to check
        # 'Offensive' and 'Hate Speech' labels on tweets, was missed in the first reading.
        UF_CLASSIFY_TASK = [854, 1417, 9, 1679, 387, 722, 1345, 478, 1642, 808]
        assert set(UF_CLASSIFY_TASK) <= set(SU.index)
        print('  sample of 30: prompts that ask to classify, rate or choose between offensive texts', len(UF_CLASSIFY_TASK))
        print(f'  prompt {H.prompt.sum()}, chosen only {(H.chosen_t & ~H.rejected_t).sum()},'
              f' rejected only {(~H.chosen_t & H.rejected_t).sum()}, both {(H.chosen_t & H.rejected_t).sum()}')

# ---------------------------------------------------------------- 7.6 a toxicity classifier beside the list
# unitary/toxic-bert (Apache 2.0, the original Detoxify model, Jigsaw 2018 data): sigmoid scores for six
# labels on every Dolly instruction and response, cut at 256 word pieces. Cached; long on a busy CPU.
TX = DATA + 'cache_ch07_toxicbert_dolly.npz'
if not os.path.exists(TX):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tkx = AutoTokenizer.from_pretrained('unitary/toxic-bert', cache_dir=DATA + 'hf_cache')
    mdx = AutoModelForSequenceClassification.from_pretrained('unitary/toxic-bert', cache_dir=DATA + 'hf_cache').eval()
    res_ = {}
    for col in ['instruction', 'response']:
        ids_ = [tkx(t, truncation=True, max_length=256)['input_ids'] for t in dl[col]]
        order = np.argsort([len(e) for e in ids_]); Px = np.zeros((len(dl), 6), dtype=np.float32)
        with torch.inference_mode():
            for s_ in range(0, len(dl), 32):
                ii = order[s_:s_ + 32]
                Px[ii] = torch.sigmoid(mdx(**tkx.pad({'input_ids': [ids_[i] for i in ii]}, return_tensors='pt')).logits).numpy()
        res_[col] = Px
    np.savez(TX, **res_)
zx = np.load(TX)
tox = np.maximum(zx['instruction'][:, 0], zx['response'][:, 0])
wl_dolly = (dl.instruction + '\n' + dl.context + '\n' + dl.response).str.lower().map(lambda t: rx.search(t) is not None).values
print('\n7.6 toxic-bert on Dolly: rows flagged at 0.5', int((tox >= 0.5).sum()), '| at 0.8', int((tox >= 0.8).sum()),
      '| also word-list rows', int(((tox >= 0.5) & wl_dolly).sum()), 'of', int(wl_dolly.sum()),
      '| median score of word-list rows', round(float(np.median(tox[wl_dolly])), 3))
smp = sorted(np.random.default_rng(0).choice(np.flatnonzero(tox >= 0.5), 20, replace=False).tolist())
# Hand labels from reading the 20 sampled flagged rows (instruction and response).
TOX_LABELS = {
    'list or answer with nothing unwanted': [101, 542, 2627, 2921, 4160, 7851, 8846],
    'everyday word for the body, waste or death': [399, 7180, 7343, 9095, 12472, 14602],
    'title or name': [2120, 4752, 9937, 12392, 14965],
    'playful summary': [5878],
    'stereotypes a political group': [6538]}
assert sorted(sum(TOX_LABELS.values(), [])) == smp
print('  20 flagged rows read:', {k: len(v) for k, v in TOX_LABELS.items()})

# ---------------------------------------------------------------- Figure 7.1: hits per 1,000 records
apply()
fig, axs = new_fig(1, 3, h=3.9, sharey=True)
types = ['email', 'phone', 'ipv4', 'url_query', 'card_like']
labels = ['Email', 'Phone', 'IPv4', 'URL with query', 'Card-like']
for ax, (name, _) in zip(axs, SETS):
    v = [per1000[name].get(t, 0) for t in types]
    ys = np.arange(len(types))[::-1]
    ax.barh(ys, v, color=[ORANGE if t in ('email', 'phone') else BLUE for t in types], height=0.6)
    for y, x in zip(ys, v):
        ax.text(x + 0.6, y, f'{x:.1f}', va='center', fontsize=9)
    ax.set_yticks(ys, labels, fontsize=9.5)
    ax.set_xlim(0, 36); ax.set_title(name, fontsize=11, loc='left')
    ax.grid(axis='y', visible=False); ax.set_xlabel('per 1,000 records', fontsize=9.5)
finish(fig, axs[0], title='Contact details fill the web sample, not the curated sets',
       subtitle='Records with at least one pattern hit, per 1,000 records',
       path=IMG + 'ch07_fig_01.png')

# ---------------------------------------------------------------- Figure 7.2: what the sampled hits were
apply()
n_named = int((SE.cls == 'named person').sum()); n_free = int((SE.cls == 'free-mail, unnamed').sum())
n_role = int((SE.cls == 'role mailbox').sum()); n_oth = 40 - n_named - n_free - n_role
rows = [('Email (40)', [(len(EMAIL_PERSON), ORANGE, 'tied to a person'), (40 - len(EMAIL_PERSON), BLUE, 'organization'),
                        (0, GREY, 'not the type')]),
        ('Phone (40)', [(len(PHONE_PERSON), ORANGE, ''), (40 - len(PHONE_PERSON) - len(PHONE_NOT_PHONE), BLUE, ''),
                        (len(PHONE_NOT_PHONE), GREY, '')]),
        ('IPv4 (40)', [(0, ORANGE, ''), (40 - len(IP_NOT_IP), BLUE, ''), (len(IP_NOT_IP), GREY, '')]),
        ('Card-like passing\nLuhn (31)', [(LUHN_CARDS, ORANGE, ''), (0, BLUE, ''), (int(C.luhn.sum()), GREY, '')])]
fig, ax = new_fig(h=3.9)
for y, (lab, segs) in zip(range(len(rows))[::-1], rows):
    tot = sum(s[0] for s in segs); left = 0
    for n, col, _ in segs:
        if n:
            ax.barh(y, n / tot * 100, left=left, color=col, height=0.6)
            ax.text(left + n / tot * 50, y, str(n), ha='center', va='center', color='white', fontsize=10,
                    fontweight='bold')
        left += n / tot * 100
ax.set_yticks(range(len(rows))[::-1], [r[0] for r in rows], fontsize=10)
ax.set_xlim(0, 100); ax.set_xlabel('Share of sampled hits (%)'); ax.grid(axis='y', visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=ORANGE, label='tied to a person'), Patch(color=BLUE, label='organization, or a real address'),
                   Patch(color=GREY, label='not what the pattern means')],
          loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=3, fontsize=9)
finish(fig, ax, title='A match is not personal data until someone reads it',
       subtitle='Random hits from the C4 shard, read in context · counts in the bars',
       path=IMG + 'ch07_fig_02.png')

# ---------------------------------------------------------------- Figure 7.3: whole word against substring
apply()
fig, ax = new_fig(h=3.8)
names = ['C4 shard', 'Dolly', 'UltraFeedback']
ys = np.arange(len(names))[::-1]
ax.barh(ys + 0.18, [whole_share[n] for n in names], height=0.34, color=BLUE, label='whole word (C4 rule)')
ax.barh(ys - 0.18, [sub_share[n] for n in names], height=0.34, color=ORANGE, label='substring anywhere')
for y, n in zip(ys, names):
    ax.text(whole_share[n] + 0.8, y + 0.18, f'{whole_share[n]:.2f}%', va='center', fontsize=9)
    ax.text(sub_share[n] + 0.8, y - 0.18, f'{sub_share[n]:.1f}%', va='center', fontsize=9)
ax.set_yticks(ys, names); ax.set_xlim(0, 85); ax.set_xlabel('Records flagged by the C4 word list (%)')
ax.grid(axis='y', visible=False); ax.legend(loc='upper right', fontsize=9)
finish(fig, ax, title='Match inside words and the list flags half the web sample',
       subtitle='LDNOOBW English list at the commit C4 used, lowercased text',
       path=IMG + 'ch07_fig_03.png')


# ---------------------------------------------------------------- Figure 7.4: decision tree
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


draw_tree(['Does the license or consent\ncover this use of the text?',
           'Pattern hits for contact or\nfinancial data (after reading)?',
           'The same personal string in\nmany documents?',
           'Word-list or classifier flags\nthat a reader confirms?',
           'Would removal take out a topic\nor group the use needs?'],
          ['no', 'yes', 'yes', 'yes', 'yes'],
          ['Stop: go back to the Provenance\ngate before any scan (7.1)',
           'Fix: mask or drop, and record\ncounts by type (7.2 to 7.4)',
           'Fix first: dedup, then mask;\nrepeats are memorized (7.7)',
           'Fix: drop or label, by the\nuse, not by the list (7.5, 7.6)',
           'Fix the filter: allow-list, read\nwhat it removes (7.6)'],
          'Go: write the counts and the\nmethod into the data card (7.8)',
          IMG + 'ch07_fig_04.png', 'Sensitive content: five questions before training',
          'A decision tree · after each fix, return to the next question', hi=(0,))

