# nmt_utils.py - helpers for Phase 3 and later phases:
# tokenisation, IBM-style word alignment, constituent spans, the gamma score of the paper, negative sampling, word-to-subword mapping.
import re, math
from collections import defaultdict
import numpy as np

# ---------------------------------------------------------------- tokenisation
DAR_RE = re.compile(r"[A-Za-z0-9\u00C0-\u024F]+(?:['\u2019\-][A-Za-z0-9\u00C0-\u024F]+)*")
EN_RE = re.compile(r"[A-Za-z0-9\u00C0-\u024F]+(?:['\u2019][A-Za-z\u00C0-\u024F]+)*")
CONTR = re.compile(r"^(.+?)(n['\u2019]t|['\u2019]s|['\u2019]re|['\u2019]ve|['\u2019]ll|['\u2019]d|['\u2019]m)$", re.I)
REP_RE = re.compile(r"(.)\1{2,}")

def dar_tokens(text):
    # words of a Latin-script Darija sentence with character offsets; digits inside words are kept (3, 7, 9 are letters)
    return [(m.group(0), m.start(), m.end()) for m in DAR_RE.finditer(text)]

def en_tokens(text):
    # English words with character offsets; contractions are split PTB-style (do + n't, it + 's)
    out = []
    for m in EN_RE.finditer(text):
        w, s, e = m.group(0), m.start(), m.end()
        c = CONTR.match(w)
        if c:
            a, b = c.group(1), c.group(2)
            out.append((a, s, s + len(a))); out.append((b, s + len(a), e))
        else:
            out.append((w, s, e))
    return out

def norm_dar(w):
    # alignment-only normalisation: lower case and collapse stretched letters ("bzzzaf" -> "bzzaf")
    return REP_RE.sub(r"\1\1", w.lower())

def norm_en(w):
    return w.lower()

# ---------------------------------------------------------------- IBM-1 with a diagonal prior (fast_align style)
class IBMDiag:
    # t[src_word][tgt_word] = P(tgt_word | src_word); position prior favours the diagonal; NULL word included
    def __init__(self, p0=0.08, lam=4.0):
        self.p0, self.lam = p0, lam
        self.t, self.init, self.history = {}, 1e-3, []

    def _prior(self, m, n, j):
        i = np.arange(1, m + 1) / m
        w = np.exp(-self.lam * np.abs(i - (j + 1) / n))
        w = w / w.sum()
        return np.concatenate(([self.p0], (1.0 - self.p0) * w))

    def _post(self, f, e, j, n):
        m = len(f) - 1
        tv = np.fromiter((self.t.get(fi, {}).get(e, self.init) for fi in f), dtype=float, count=m + 1)
        post = self._prior(m, n, j) * tv
        z = post.sum()
        return post / z, z

    def train(self, pairs, iters=6):
        self.init = 1.0 / max(1, len({w for _, tgt in pairs for w in tgt}))
        for _ in range(iters):
            counts = defaultdict(lambda: defaultdict(float)); ll, n_tok = 0.0, 0
            for src, tgt in pairs:
                if not src or not tgt:
                    continue
                f, n = ['<NULL>'] + list(src), len(tgt)
                for j, e in enumerate(tgt):
                    post, z = self._post(f, e, j, n)
                    ll += math.log(z); n_tok += 1
                    for fi, p in zip(f, post):
                        counts[fi][e] += p
            self.t = {fi: {e: c / sum(d.values()) for e, c in d.items()} for fi, d in counts.items()}
            self.history.append(ll / max(1, n_tok))
        return self

    def align(self, src, tgt):
        # for every target position: index of the aligned source word (0-based), or -1 for NULL
        if not src or not tgt:
            return [-1] * len(tgt)
        f, n = ['<NULL>'] + list(src), len(tgt)
        return [int(np.argmax(self._post(f, e, j, n)[0])) - 1 for j, e in enumerate(tgt)]

    def prob(self, tgt_word, src_word, floor=1e-6):
        return max(self.t.get(src_word, {}).get(tgt_word, 0.0), floor)

def symmetrize(dar_of_en, en_of_dar):
    # dar_of_en[j] = Darija index aligned to English word j (or -1); en_of_dar[i] = English index aligned to Darija word i
    A = {(i, j) for j, i in enumerate(dar_of_en) if i >= 0}
    B = {(i, j) for i, j in enumerate(en_of_dar) if j >= 0}
    return sorted(A & B), sorted(A | B)

# ---------------------------------------------------------------- constituent spans (word indices, end exclusive)
def trivial_spans(n, kind='balanced', drop_root=True):
    # internal-node spans (length >= 2) of a trivial binary tree over n words
    spans = []
    if kind == 'balanced':
        def rec(a, b):
            if b - a < 2:
                return
            spans.append((a, b)); mid = (a + b + 1) // 2
            rec(a, mid); rec(mid, b)
        rec(0, n)
    elif kind == 'right':
        spans = [(i, n) for i in range(0, n - 1)]
    elif kind == 'left':
        spans = [(0, j) for j in range(n, 1, -1)]
    else:
        raise ValueError(kind)
    return [s for s in spans if not (drop_root and s == (0, n))]

def project_span(links, a, b, strict=True):
    # project the English span [a, b) onto Darija through links (i_dar, j_en); None if impossible or inconsistent
    ds = [i for i, j in links if a <= j < b]
    if not ds:
        return None
    lo, hi = min(ds), max(ds) + 1
    if strict and any(lo <= i < hi and not (a <= j < b) for i, j in links):
        return None
    return (lo, hi)

# ---------------------------------------------------------------- the gamma score of the paper (Eqs. 3-4), in log space
def prob_matrices(dar, en, m_dar_given_en, m_en_given_dar, floor=1e-6):
    # M_de[i, j] = P(dar_i | en_j);  M_ed[j, i] = P(en_j | dar_i)
    M_de = np.array([[m_dar_given_en.prob(d, e, floor) for e in en] for d in dar])
    M_ed = np.array([[m_en_given_dar.prob(e, d, floor) for d in dar] for e in en])
    return M_de, M_ed

def _log_alpha(M, A, B, floor=1e-6):
    if len(A) == 0:
        return 0.0
    if len(B) == 0:
        return len(A) * math.log(floor)
    return float(np.log(M[np.ix_(A, B)].mean(axis=1)).sum())

def log_gamma(M_de, M_ed, s, t, m, n):
    S, T = np.arange(s[0], s[1]), np.arange(t[0], t[1])
    Sb = np.concatenate([np.arange(0, s[0]), np.arange(s[1], m)]).astype(int)
    Tb = np.concatenate([np.arange(0, t[0]), np.arange(t[1], n)]).astype(int)
    return (_log_alpha(M_de, S, T) + _log_alpha(M_ed, T, S) + _log_alpha(M_de, Sb, Tb) + _log_alpha(M_ed, Tb, Sb))

def extract_pairs(dar_spans, en_spans, M_de, M_ed, m, n, min_lg=None, length_norm=False):
    # the paper's rule: for every source constituent keep the target constituent with the highest gamma
    out = []
    for s in dar_spans:
        best = None
        for t in en_spans:
            lg = log_gamma(M_de, M_ed, s, t, m, n)
            if length_norm:
                lg /= (s[1] - s[0]) + (t[1] - t[0])
            if best is None or lg > best[1]:
                best = (t, lg)
        if best is not None and (min_lg is None or best[1] >= min_lg):
            out.append((s, best[0], best[1]))
    return out

def projected_pairs(en_spans, links, m, n, M_de, M_ed, strict=True, drop_whole=True):
    out = []
    for t in en_spans:
        s = project_span(links, t[0], t[1], strict)
        if s is None or (drop_whole and s == (0, m)):
            continue
        out.append((s, t, log_gamma(M_de, M_ed, s, t, m, n)))
    return out

def link_consistency(links, s, t):
    # (precision, recall): share of links leaving the Darija span that land inside the English span, and the reverse
    ins = [(i, j) for i, j in links if s[0] <= i < s[1]]
    int_ = [(i, j) for i, j in links if t[0] <= j < t[1]]
    p = sum(1 for i, j in ins if t[0] <= j < t[1]) / len(ins) if ins else None
    r = sum(1 for i, j in int_ if s[0] <= i < s[1]) / len(int_) if int_ else None
    return p, r

# ---------------------------------------------------------------- negatives for the discriminator
class NegSampler:
    # sentence level: 19 wrong English sentences with |length difference| <= 3; constituent level: 19 other English constituents
    def __init__(self, en_lens, en_keys, seed=0, maxdiff=3):
        self.lens = np.asarray(en_lens); self.rng = np.random.default_rng(seed); self.maxdiff = maxdiff
        kid = {}
        self.key_ids = np.array([kid.setdefault(k, len(kid)) for k in en_keys])
        self.by_len = defaultdict(list)
        for i, L in enumerate(self.lens):
            self.by_len[int(L)].append(i)
        self._cache = {}

    def _cands(self, L):
        if L not in self._cache:
            ids = [i for d in range(-self.maxdiff, self.maxdiff + 1) for i in self.by_len.get(L + d, [])]
            self._cache[L] = np.array(ids, dtype=int)
        return self._cache[L]

    def sentences(self, i, k=19):
        c = self._cands(int(self.lens[i]))
        c = c[self.key_ids[c] != self.key_ids[i]]
        if len(c) == 0:
            return []
        return self.rng.choice(c, size=k, replace=len(c) < k).tolist()

    def constituents(self, i, true_span, spans_by_sent, k=19):
        same = [(i, sp) for sp in spans_by_sent[i] if sp != tuple(true_span)]
        pool = [j for j, sp in enumerate(spans_by_sent) if sp]
        out = []
        while len(out) < k:
            if same and self.rng.random() < 0.5:
                out.append(same[int(self.rng.integers(len(same)))])
            else:
                j = pool[int(self.rng.integers(len(pool)))]
                if j == i:
                    continue
                out.append((j, spans_by_sent[j][int(self.rng.integers(len(spans_by_sent[j])))]))
        return out

# ---------------------------------------------------------------- word spans -> subword (SentencePiece) spans
def words_to_piece_spans(text, word_char_spans, pieces):
    # pieces: SentencePiece pieces of `text` without special tokens. Returns [(p_start, p_end)] per word, or None on a mismatch.
    nospace = ''.join(text.split())
    surfaces = [p.replace('\u2581', '') for p in pieces]
    if ''.join(surfaces) != nospace:
        return None
    offs = np.cumsum([0] + [len(s) for s in surfaces])
    idx, k = [], 0
    for ch in text:
        if ch.isspace():
            idx.append(None)
        else:
            idx.append(k); k += 1
    out = []
    for cs, ce in word_char_spans:
        a, b = idx[cs], idx[ce - 1] + 1
        p0 = int(np.searchsorted(offs, a, side='right')) - 1
        p1 = int(np.searchsorted(offs, b - 1, side='right')) - 1
        out.append((p0, p1 + 1))
    return out

def span_to_pieces(span, word_pieces):
    return (word_pieces[span[0]][0], word_pieces[span[1] - 1][1])
