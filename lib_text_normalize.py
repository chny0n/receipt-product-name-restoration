"""
Normalize raw receipt product-name text (`product` column) so that
different spellings/spacing/punctuation of the same real-world item
can be matched to each other, independent of whether `product_code`
was assigned.
"""
import re
import unicodedata

# common noise tokens seen on receipts: brand marks, packaging units, promo text
_UNIT_PAT = re.compile(r"\d+(\.\d+)?\s*(kg|g|ml|l|개|팩|봉|box|박스|입|매)\b", re.IGNORECASE)
_PAREN_PAT = re.compile(r"[\(\[][^)\]]*[\)\]]")
_PUNCT_PAT = re.compile(r"[^\w가-힣]+")
_WS_PAT = re.compile(r"\s+")

# NOTE: candidate rules to loosen matching further (treating "_" as a word
# separator, canonicalizing 국산/국내산/국내 wording, stripping "NEW_" promo
# prefixes) were tried and REJECTED after benchmarking on the held-out
# test: each either had zero effect or was a net accuracy loss -- e.g.
# underscore-as-separator alone gained a little coverage but lost more
# accuracy_on_covered, a net loss of correct predictions. Looser normalization
# increases collisions across the reference faster than it fixes
# real near-duplicates, so majority-vote resolution gets it wrong more
# often than it gets new coverage right. Keep this function conservative;
# closing the remaining coverage gap is method 2/3's job (fuzzy
# match / embedding), not more aggressive lexical rules here.


def normalize_product_name(raw: str) -> str:
    if raw is None:
        return ""
    s = str(raw)
    s = unicodedata.normalize("NFKC", s)
    s = _PAREN_PAT.sub(" ", s)          # drop bracketed notes, e.g. (1kg), (국내산)
    s = _UNIT_PAT.sub(" ", s)           # drop quantity/unit tokens
    s = _PUNCT_PAT.sub(" ", s)          # drop punctuation
    s = s.upper()
    s = _WS_PAT.sub(" ", s).strip()
    return s


# --- morpheme-level variant (paper experiment: does morpheme segmentation
# help methods 2/3 recover from typos?) ------------------------------------
# Uses python-mecab-ko (pure-wheel, no Java/admin rights needed -- konlpy's
# Okt was ruled out since it needs a JVM and this machine has none installed
# and no admin rights to add one). Lazily constructed once per process: the
# MeCab tagger has non-trivial init cost, and normalize_product_name_morphs
# gets called once per row.
_MECAB = None


def _get_mecab():
    global _MECAB
    if _MECAB is None:
        from mecab import MeCab
        _MECAB = MeCab()
    return _MECAB


def normalize_product_name_morphs(raw: str) -> str:
    """
    Same cleanup as normalize_product_name, then splits the result into
    morphemes and rejoins with single spaces (e.g. "유기농사과" ->
    "유기농 사과"). The idea is that an edit-
    distance/subword tokenizer downstream can recover from a typo more
    easily when a compound word is already segmented at a linguistic
    boundary, rather than being one long unbroken string where a single
    character error throws off the whole token.
    """
    s = normalize_product_name(raw)
    if not s:
        return s
    morphs = _get_mecab().morphs(s)
    return " ".join(morphs)


if __name__ == "__main__":
    # 합성 예시 (실제 영수증 데이터 아님) -- 패턴만 보여주는 용도
    tests = [
        "브랜드명상품설명텍스트",
        "PROMOLABEL과일이름",
        "사과(부사) 1.5kg",
        "  유기농  사과 [국내산] ",
    ]
    for t in tests:
        print(f"{t!r:35s} -> {normalize_product_name(t)!r}")
