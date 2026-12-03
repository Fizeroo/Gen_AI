"""Chunk ranking for document QA: dense + bilingual BM25 fused by reciprocal rank.

`rank(question, topic, chunks, scores)` is a drop-in replacement for the inline
`sorted(...)[:TOP_K]` expression in `rag.ask_docs`. `chunks` is the tuple produced
by `rag._chunks()` — `(topic, title, url, text)` per chunk — and `scores` holds the
query-to-chunk cosine similarities in the same order. See RETRIEVAL.md.
"""
from collections import Counter
from functools import lru_cache
import math
import re

TOP_K = 4
MIN_SCORE = 0.55        # same cosine gate as rag.MIN_SCORE
RRF_K = 10              # small corpus: keep the fusion sensitive to the top ranks
TOPIC_BONUS = 0.008     # soft hint, never a filter
BM25_K1, BM25_B = 1.5, 0.75
STEM = 5                # prefix stemming handles Russian and English inflection

_CYRILLIC = "а-яөүң"  # Kyrgyz ө, ү, ң keep names such as «Ысык-Көл» whole
_TOKEN = re.compile(rf"[0-9a-z{_CYRILLIC}]+")
_STOP = frozenset(
    "без был для его если есть или как какие какой когда ли мне можно над нет нужен "
    "нужна нужно она они при про сколько так там уже что чтобы это the and for with "
    "are can you your from that this have".split()
)
_TRANSLIT = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ж": "zh", "з": "z",
    "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p",
    "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch",
    "ш": "sh", "щ": "sch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    "ө": "o", "ү": "u", "ң": "ng",
})
# Russian questions meet English health and travel sources. Domain vocabulary only,
# keyed by Russian prefix; extend it from new failures, not from single gold answers.
_GLOSSARY = {
    "акклим": "acclimatization acclimatize", "болез": "illness sickness",
    "виза": "visa", "визы": "visa", "вод": "water", "высот": "altitude elevation",
    "голов": "headache", "горн": "mountain altitude", "гор": "mountain",
    "кислор": "oxygen", "лекар": "medication medicine", "маршрут": "route trail trek",
    "ночев": "sleeping night", "одышк": "dyspnea breathlessness", "озер": "lake",
    "отек": "edema", "палат": "tent", "перевал": "pass", "погод": "weather",
    "подъем": "ascent ascend", "подним": "ascent ascend", "поход": "hike hiking trek",
    "пропуск": "permit разрешение", "симптом": "symptoms", "снаряж": "gear equipment",
    "спасат": "rescue", "спуск": "descent descend", "спуст": "descent descend",
    "срочн": "urgent immediate mandatory", "трек": "trek trekking hike trail",
    "въезд": "entry", "гид": "guide",
    "бийиктик": "altitude elevation высота", "оору": "illness sickness болезнь",
    "башым": "headache головная боль", "демиг": "breathlessness одышка",
    "уруксат": "permit разрешение пропуск", "чек": "border граница",
    "аба": "weather погода", "ырай": "weather forecast погода",
    "кийим": "clothes gear одежда", "жабдык": "gear equipment снаряжение",
    "куткар": "rescue спасатели", "кычкылтек": "oxygen кислород",
    "төлө": "payment оплата", "кире": "entry вход", "жол": "trail route тропа",
}


def _words(text):
    return _TOKEN.findall(text.casefold().replace("ё", "е"))


def _terms(words):
    return [w[:STEM] for w in words if (len(w) > 1 or w.isdigit()) and w not in _STOP]


def _query_terms(question):
    words = _words(question)
    extra = []
    for word in words:
        if re.fullmatch(f"[{_CYRILLIC}]+", word):
            extra.append(word.translate(_TRANSLIT))  # place names: каракол -> karakol
        extra.extend(e for prefix, english in _GLOSSARY.items()
                     if word.startswith(prefix) for e in english.split())
    return set(_terms(words + extra))


def english_terms(question):
    """A short cross-language dense query for matches in English documents."""
    words = _words(question)
    terms = list(dict.fromkeys(term for word in words for prefix, translation in _GLOSSARY.items()
                               if word.startswith(prefix) for term in translation.split()
                               if term.isascii()))
    return " ".join(terms) if len(terms) >= 3 else ""


@lru_cache(maxsize=4)
def _bm25_index(chunks):
    docs = [Counter(_terms(_words(f"{title} {text}"))) for _, title, _, text in chunks]
    lengths = [sum(doc.values()) for doc in docs]
    df = Counter(term for doc in docs for term in doc)
    n = len(docs)
    idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    return docs, lengths, max(sum(lengths) / n, 1.0) if n else 1.0, idf


def bm25_scores(question, chunks):
    """BM25 of the expanded question against `title + text` of every chunk."""
    docs, lengths, avgdl, idf = _bm25_index(tuple(chunks))
    terms = [t for t in _query_terms(question) if t in idf]
    out = []
    for doc, length in zip(docs, lengths):
        norm = BM25_K1 * (1 - BM25_B + BM25_B * length / avgdl)
        out.append(sum(idf[t] * doc[t] * (BM25_K1 + 1) / (doc[t] + norm)
                       for t in terms if t in doc))
    return out


def rank(question, topic, chunks, scores, top_k=TOP_K, min_score=MIN_SCORE):
    """Return up to `top_k` chunk indices, best first.

    Only chunks with cosine >= `min_score` are eligible, so the abstain gate matches
    the baseline. Eligible chunks are ordered by reciprocal-rank fusion of the dense
    ranking and the BM25 ranking, plus a soft bonus for the routed topic.
    """
    if len(scores) != len(chunks):
        raise ValueError("scores and chunks differ in length")
    eligible = [i for i in range(len(chunks)) if scores[i] >= min_score]
    if not eligible:
        return []
    lexical = bm25_scores(question, chunks)
    fused = Counter()
    for position, i in enumerate(sorted(eligible, key=lambda i: (-scores[i], i)), 1):
        fused[i] += 1 / (RRF_K + position)
    lexical_order = sorted((i for i in eligible if lexical[i] > 0), key=lambda i: (-lexical[i], i))
    for position, i in enumerate(lexical_order, 1):
        fused[i] += 1 / (RRF_K + position)
    if topic is not None:
        for i in eligible:
            fused[i] += TOPIC_BONUS * (chunks[i][0] == topic)
    return sorted(eligible, key=lambda i: (-fused[i], i))[:top_k]
