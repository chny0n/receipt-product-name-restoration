"""
Shared benchmark for the 3 code-restoration approaches (rule-based /
string-similarity / embedding-clustering).

Key idea: we don't need hand-labeled ground truth. Rows from 2021-2025
already carry a real product_code. So we hide the code for a held-out
sample of post-2021 rows, keep the rest as "reference" (what a method is
allowed to learn from), and score each method's predicted code against the
real one. Whichever method scores best on this proxy task is the one we
trust to run on the real target: 2016-2020 rows, where product_code is
genuinely unknown and there's no ground truth to check against.

Usage for each teammate: implement a function
    predict_batch(test: pd.DataFrame, reference: pd.DataFrame) -> list/array
        of predicted product_code (or None) aligned to test.index
and call evaluate(predict_batch, reference, test).
"""
import pandas as pd
import time
from pathlib import Path

# 원본 데이터(parquet)는 농촌진흥청 데이터 이용 서약에 따라 포함하지 않음 --
# 실제 실행 시 본인 환경의 parquet 폴더 경로로 교체
PARQ = Path("./data/parquet")
EMBED_CACHE = Path(__file__).parent / "embed_cache"

COLS = ["wide_category", "year", "detail", "product", "product_code"]

# The 15 raw category parquet files -- `_work/parquet/` also holds our own
# derived outputs (precode_restored_*, adoption_curve_*, etc.), which don't
# share these files' schema. `categories=None` used to mean "glob every
# .parquet in the folder," which silently broke (ArrowInvalid: missing
# column) the moment a derived file landed in there -- found 2026-09-25
# when a stage-2 script needed the full cross-category raw data. Now
# `categories=None` means "these 15," not "whatever's in the folder."
RAW_CATEGORIES = [
    "가공식품", "건과_견과류", "곡물류", "과일과채혼합", "과일류", "과채류",
    "근채류", "기타채소류", "나물류", "서류", "수산물", "엽경채류",
    "조미채류", "축산물", "특작류",
]


def load_all(categories=None, columns=None) -> pd.DataFrame:
    """
    `categories=None` (default) loads all 15 raw categories (see
    RAW_CATEGORIES) -- pass an explicit list to scope to fewer.
    `columns=None` (default) reads the base COLS set -- small and safe for
    the full all-category case this was originally written for.
    Pass an explicit column list to pull additional fields for a specific
    scope (e.g. panel_code_new/shop_day for stage-2 trial/repeat analysis,
    which COLS never included -- that gap wasn't caught until 2026-09-25).
    Every requested column must exist in every matched category's parquet
    file (pd.read_parquet raises otherwise) -- e.g. the teammate's quantity/
    country/unit-cost imputation columns (*_filled, *_fill_method) only
    exist on 과일류/과일과채혼합/건과_견과류 (FRUIT_CORE), not other
    categories, so don't request those columns together with a categories
    list that includes non-enriched categories.
    """
    categories = categories if categories is not None else RAW_CATEGORIES
    cols = columns if columns is not None else COLS
    frames = []
    for f in sorted(PARQ.glob("*.parquet")):
        if f.stem not in categories:
            continue
        frames.append(pd.read_parquet(f, columns=cols))
    return pd.concat(frames, ignore_index=True)


def build_benchmark(df: pd.DataFrame, test_size: int = 3000, seed: int = 42):
    """
    Returns (reference, test, pre2021):
      - reference: post-2021 rows (known code) minus the held-out test rows
                   -> this is the "historical knowledge" each method may use
      - test: held-out post-2021 rows, used to score predictions
      - pre2021: 2016-2020 rows (product_code always NaN) -> the real,
                 unlabeled target the winning method will run on for the
                 actual deliverable
    Test is stratified by `detail` so rare 소분류 aren't skipped, then
    capped to test_size rows total.
    """
    post = df[(df["year"] >= 2021) & df["product_code"].notna()]
    pre = df[df["year"] <= 2020]

    frac = min(1.0, test_size / len(post))
    test = post.groupby("detail", group_keys=False).apply(
        lambda g: g.sample(max(1, int(round(len(g) * frac))), random_state=seed),
        include_groups=False,
    )
    test = df.loc[test.index]  # restore dropped groupby columns (detail)
    if len(test) > test_size:
        test = test.sample(test_size, random_state=seed)
    reference = post.drop(test.index)
    return reference, test, pre


def compute_oov_flags(test: pd.DataFrame, reference: pd.DataFrame, normalize_fn=None) -> pd.Series:
    """
    Paper-scope OOV flag: method-independent,
    computed purely from the data, BEFORE any method runs or produces a
    prediction. True exactly when the test row's (detail, normalized
    product text) pair has no exact match anywhere in the reference set --
    i.e. this is literally a product-name string the restoration pipeline
    has never seen, regardless of which method later gets asked to guess
    its code.

    Deliberately NOT based on any method's own confidence/score_cutoff
    (rule-based's "not in dict", similarity/embedding's score threshold) --
    those differ in scale per method and would make the OOV populations
    different for each method, which defeats the point of comparing the
    same OOV rows across methods. Also deliberately never used to filter
    test rows out: the whole point of this flag is to measure the accuracy
    GAP between OOV and non-OOV rows, so excluding OOV rows would erase the
    exact thing this flag exists to surface.
    """
    from lib_text_normalize import normalize_product_name

    normalize_fn = normalize_fn or normalize_product_name
    ref = reference.copy()
    ref["norm"] = ref["product"].map(normalize_fn)
    known_keys = set(zip(ref["detail"], ref["norm"]))
    t_norm = test["product"].map(normalize_fn)
    is_oov = [(d, n) not in known_keys for d, n in zip(test["detail"], t_norm)]
    return pd.Series(is_oov, index=test.index, name="is_oov")


def evaluate(predict_batch_fn, reference: pd.DataFrame, test: pd.DataFrame, label: str = "",
             oov: pd.Series | None = None) -> dict:
    t0 = time.perf_counter()
    preds = predict_batch_fn(test, reference)
    elapsed = time.perf_counter() - t0

    t = test.assign(pred_code=preds)
    covered = t["pred_code"].notna()
    coverage = covered.mean()
    acc_on_covered = (t.loc[covered, "pred_code"] == t.loc[covered, "product_code"]).mean() if covered.any() else 0.0
    # build explicitly as a plain bool Series so uncovered rows count as
    # wrong instead of being silently skipna'd out of .mean() (pandas
    # nullable-dtype comparisons against NA return NA, not False)
    correct = pd.Series(False, index=t.index)
    correct.loc[covered] = (t.loc[covered, "pred_code"] == t.loc[covered, "product_code"]).values
    overall_acc = correct.mean()
    rows_per_sec = len(t) / elapsed if elapsed > 0 else float("inf")

    print(f"[{label}] n_test={len(t)} coverage={coverage:.1%} "
          f"accuracy_on_covered={acc_on_covered:.1%} overall_accuracy={overall_acc:.1%} "
          f"elapsed={elapsed:.1f}s ({rows_per_sec:.0f} rows/s)")
    result = {
        "label": label, "n_test": len(t), "coverage": coverage,
        "accuracy_on_covered": acc_on_covered, "overall_accuracy": overall_acc,
        "elapsed_sec": elapsed, "rows_per_sec": rows_per_sec,
    }

    if oov is not None:
        oov = oov.reindex(t.index)
        n_oov = int(oov.sum())
        n_non_oov = int((~oov).sum())
        acc_oov = correct[oov].mean() if n_oov else float("nan")
        acc_non_oov = correct[~oov].mean() if n_non_oov else float("nan")
        cov_oov = covered[oov].mean() if n_oov else float("nan")
        cov_non_oov = covered[~oov].mean() if n_non_oov else float("nan")
        print(f"    -> OOV n={n_oov} ({n_oov/len(t):.1%} of test) coverage={cov_oov:.1%} accuracy={acc_oov:.1%}  |  "
              f"non-OOV n={n_non_oov} coverage={cov_non_oov:.1%} accuracy={acc_non_oov:.1%}")
        result.update({
            "n_oov": n_oov, "n_non_oov": n_non_oov,
            "coverage_oov": cov_oov, "coverage_non_oov": cov_non_oov,
            "accuracy_oov": acc_oov, "accuracy_non_oov": acc_non_oov,
        })
    return result


# --- baseline #1: rule-based exact-match after normalization ---------------
def predict_rule_based_batch(test: pd.DataFrame, reference: pd.DataFrame):
    from lib_text_normalize import normalize_product_name

    ref = reference.copy()
    ref["norm"] = ref["product"].map(normalize_product_name)
    # majority-vote code per (detail, normalized text) pair -- vectorized
    # (a groupby().agg(lambda: value_counts().idxmax()) here would run a
    # Python-level callback per group and be very slow on the full dataset)
    counts = ref.groupby(["detail", "norm", "product_code"]).size().reset_index(name="n")
    counts = counts.sort_values("n", ascending=False).drop_duplicates(subset=["detail", "norm"])
    lut = counts.set_index(["detail", "norm"])["product_code"]

    t = test.copy()
    t["norm"] = t["product"].map(normalize_product_name)
    keys = list(zip(t["detail"], t["norm"]))
    return [lut.get(k) for k in keys]


def _reference_candidates(reference: pd.DataFrame, normalize_fn=None) -> pd.DataFrame:
    """
    Same majority-vote (detail, norm) -> product_code table the rule-based
    method builds, reused as the candidate pool for methods 2/3: they search
    for the closest candidate instead of requiring an exact key match.
    `normalize_fn` defaults to normalize_product_name; pass
    normalize_product_name_morphs (lib_text_normalize) for the
    morpheme-segmentation paper experiment.
    """
    from lib_text_normalize import normalize_product_name

    normalize_fn = normalize_fn or normalize_product_name
    ref = reference.copy()
    ref["norm"] = ref["product"].map(normalize_fn)
    counts = ref.groupby(["detail", "norm", "product_code"]).size().reset_index(name="n")
    return counts.sort_values("n", ascending=False).drop_duplicates(subset=["detail", "norm"])


# --- baseline #2: string-similarity nearest match (rapidfuzz) ---------------
def predict_similarity_batch(test: pd.DataFrame, reference: pd.DataFrame, score_cutoff: float = 88.0,
                              normalize_fn=None):
    """
    For each test row, finds the reference candidate (within the same
    `detail`) whose normalized text is most similar by edit-distance-based
    string similarity (token_sort_ratio, 0-100, tolerant of word-order
    differences), rather than requiring an exact match like method 1.
    Returns None (no prediction) when the best match scores below
    `score_cutoff` -- this is a deliberate "decline to guess" threshold for
    the team's coverage/accuracy bake-off (mirrors method 1's "not in
    dictionary" case); it is NOT the same thing as the paper's data-driven
    OOV flag (see compute_oov_flags) and shouldn't be reused as one.

    Default raised from 60->88 (2026-09-18) after manual review on the real
    restoration target found the earlier default badly overcovers: low
    cutoffs accept a lot of matches that turn out wrong, and accuracy only
    reaches an acceptable level at 88+; raising it further barely helps
    accuracy while losing coverage, so 88 is the balance point. Don't lower
    this without re-validating on a fresh manual sample -- this benchmark's
    same-era accuracy_on_covered numbers are NOT a safe proxy for this
    threshold (manual review on the temporally-distant real target found
    meaningfully lower accuracy at the same cutoff than the same-era
    benchmark suggested).
    """
    import numpy as np
    from rapidfuzz import process, fuzz
    from lib_text_normalize import normalize_product_name

    normalize_fn = normalize_fn or normalize_product_name
    candidates = _reference_candidates(reference, normalize_fn=normalize_fn)
    t = test.copy()
    t["norm"] = t["product"].map(normalize_fn)
    preds = pd.Series(None, index=t.index, dtype=object)

    for detail, grp in candidates.groupby("detail"):
        sub = t[t["detail"] == detail]
        if sub.empty:
            continue
        choices = grp["norm"].tolist()
        codes = grp["product_code"].tolist()
        # dedupe: real restoration targets repeat the same popular item
        # text many times -- scoring
        # every duplicate separately wastes cdist/embedding time for no
        # extra information, so match each UNIQUE query text once and
        # broadcast the result back to every row that shares it.
        uniq_queries = sub["norm"].drop_duplicates().tolist()

        sim = np.asarray(process.cdist(uniq_queries, choices, scorer=fuzz.token_sort_ratio, workers=-1))
        best_idx = sim.argmax(axis=1)
        best_score = sim[np.arange(len(uniq_queries)), best_idx]
        matched = {q: (codes[i] if s >= score_cutoff else None)
                   for q, i, s in zip(uniq_queries, best_idx, best_score)}
        preds.loc[sub.index] = sub["norm"].map(matched)

    return preds.tolist()


# --- baseline #3: local embedding nearest match (ONNX Runtime, no torch) ---
# The development machine's application control policy blocks torch's
# native DLLs outright -- reproducible, not a transient scan delay. So this
# runs the model through onnxruntime (Microsoft-signed, passes the policy)
# instead of sentence-transformers/torch. jhgan/ko-sroberta-multitask
# happens to already publish a pre-exported onnx/model.onnx on the HF Hub,
# so no torch is needed even to export it -- verified the onnx output is
# numerically identical to the torch SentenceTransformer output (same
# cosine similarity to 15 decimal places on a test pair) before relying on
# it. If torch is available in your environment, this
# whole block can be swapped back for `SentenceTransformer(...).encode()`
# with no change to callers -- _embed_texts()'s signature/caching is the
# same either way.
_ONNX_PIPELINE_CACHE: dict = {}

# Paper experiment (2026-10-27): compare the current baseline embedding model
# against several alternatives, since an oversized general-purpose
# embedding model can underperform on a narrow domain compared with a
# smaller or language-specific one -- so model CHOICE itself is a variable
# to test, not just a fixed implementation detail.
#
# Every entry here was verified (2026-10-27, HF Hub API query) to already
# publish a pre-exported onnx/model.onnx -- this machine's Windows Smart App
# Control policy permanently blocks torch (see module docstring above this
# dict's section), so only models that already have ONNX on the Hub are
# runnable here at all; anything else (KoSimCSE, KR-SBERT, KoE5 -- the
# actually-Korean-specific SBERT models) needs a one-time torch-based export done on a *different*
# machine (no RDA data involved in that step, so the no-third-party-transfer
# rule doesn't apply) before it can be added here.
# `prefix`: some models (E5 family) are trained with a "query: "/"passage: "
# instruction prefix and score much worse without it; for this symmetric
# nearest-candidate-match use case (not asymmetric query-vs-passage
# retrieval), E5's own model card recommends prefixing every text with
# "query: " rather than mixing query: /passage: when both sides are
# naturally queries, so that's applied uniformly to both reference and test
# text for e5 models.
# `data_file`: BAAI/bge-m3 stores weights >2GB in an external
# onnx/model.onnx_data file alongside the small onnx/model.onnx graph file --
# both must be downloaded into the same local cache directory before
# onnxruntime can load the graph (it resolves the data file by the relative
# path recorded inside the .onnx proto).
EMBED_MODELS = {
    "jhgan/ko-sroberta-multitask": {"prefix": "", "data_file": None},
    "intfloat/multilingual-e5-small": {"prefix": "query: ", "data_file": None},
    "intfloat/multilingual-e5-base": {"prefix": "query: ", "data_file": None},
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": {"prefix": "", "data_file": None},
    "sentence-transformers/distiluse-base-multilingual-cased-v2": {"prefix": "", "data_file": None},
    "BAAI/bge-m3": {"prefix": "", "data_file": "onnx/model.onnx_data"},
}


def _get_onnx_pipeline(model_name: str):
    if model_name not in _ONNX_PIPELINE_CACHE:
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer
        import onnxruntime as ort

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        data_file = EMBED_MODELS.get(model_name, {}).get("data_file")
        if data_file is not None:
            # Models with an external .onnx_data file (e.g. BAAI/bge-m3)
            # can't use the default HF cache here: hf_hub_download symlinks
            # each file into a separate content-hash blob directory, so
            # model.onnx and model.onnx_data end up in two DIFFERENT real
            # directories -- onnxruntime's external-data loader treats that
            # as a path-escape security violation and refuses to load
            # (confirmed 2026-10-27). Forcing local_dir=... makes
            # huggingface_hub materialize real files (not symlinks) into one
            # literal directory, which keeps both files side by side.
            local_dir = Path(__file__).parent / "onnx_models" / model_name.replace("/", "_")
            hf_hub_download(model_name, data_file, local_dir=local_dir)
            onnx_path = hf_hub_download(model_name, "onnx/model.onnx", local_dir=local_dir)
        else:
            onnx_path = hf_hub_download(model_name, "onnx/model.onnx")
        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        _ONNX_PIPELINE_CACHE[model_name] = (tokenizer, session)
    return _ONNX_PIPELINE_CACHE[model_name]


def _onnx_encode(model_name: str, texts: list, batch_size: int = 128):
    """Mean-pooled, L2-normalized sentence embeddings -- replicates what
    SentenceTransformer.encode(normalize_embeddings=True) does internally,
    since we can't use that class itself without torch importable."""
    import numpy as np

    tokenizer, session = _get_onnx_pipeline(model_name)
    prefix = EMBED_MODELS.get(model_name, {}).get("prefix", "")
    input_names = {inp.name for inp in session.get_inputs()}
    out_vecs = []
    for i in range(0, len(texts), batch_size):
        batch = [prefix + t for t in texts[i:i + batch_size]] if prefix else texts[i:i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=64, return_tensors="np")
        feed = {k: v for k, v in enc.items() if k in input_names}
        # some ONNX graphs (e.g. the e5 family's exported graph) declare
        # token_type_ids as a required input even though the tokenizer for
        # that model doesn't produce one (XLM-R-style tokenizers have no
        # concept of segment ids) -- feed zeros in that case, which is what
        # the model would see for single-segment input anyway.
        if "token_type_ids" in input_names and "token_type_ids" not in feed:
            feed["token_type_ids"] = np.zeros_like(enc["input_ids"])
        last_hidden = session.run(None, feed)[0]
        mask = enc["attention_mask"][:, :, None].astype(np.float32)
        pooled = (last_hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        out_vecs.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
    return np.concatenate(out_vecs, axis=0).astype(np.float32)


def _embed_texts(texts: list, model_name: str, cache_name: str | None = None):
    """
    Encodes `texts` to L2-normalized embedding vectors. When `cache_name` is
    given, results are cached to disk (embed_cache/<cache_name>.npy) keyed by
    a hash of the exact text list, since re-embedding the unique-text
    reference set on every benchmark run is the dominant cost of method 3 --
    only the first run against a given reference set pays for it.
    """
    import hashlib
    import numpy as np

    texts = list(texts)
    cache_path = None
    if cache_name is not None:
        h = hashlib.sha1("␟".join(texts).encode("utf-8")).hexdigest()[:16]
        EMBED_CACHE.mkdir(exist_ok=True)
        cache_path = EMBED_CACHE / f"{model_name.replace('/', '_')}__{cache_name}__{h}.npy"
        if cache_path.exists():
            return np.load(cache_path)

    vecs = _onnx_encode(model_name, texts)
    if cache_path is not None:
        np.save(cache_path, vecs)
    return vecs


def predict_embedding_batch(test: pd.DataFrame, reference: pd.DataFrame, score_cutoff: float = 0.80,
                             model_name: str = "jhgan/ko-sroberta-multitask", normalize_fn=None):
    """
    Same detail-scoped nearest-candidate search as method 2, but distance is
    cosine similarity between sentence embeddings instead of string edit
    distance -- meant to catch matches where the wording differs but the
    meaning doesn't (e.g. a synonym or reordered descriptor method 2's
    character-level metric would score low). `score_cutoff` (cosine, 0-1) is
    a "decline to guess" threshold for this bake-off's coverage metric, same
    caveat as method 2's score_cutoff (not the paper's OOV flag).
    `model_name` must be a key in EMBED_MODELS. `normalize_fn` defaults to
    normalize_product_name; pass normalize_product_name_morphs for the
    morpheme-segmentation paper experiment.
    """
    import numpy as np
    from lib_text_normalize import normalize_product_name

    normalize_fn = normalize_fn or normalize_product_name
    norm_tag = getattr(normalize_fn, "__name__", "norm")
    candidates = _reference_candidates(reference, normalize_fn=normalize_fn)
    t = test.copy()
    t["norm"] = t["product"].map(normalize_fn)
    preds = pd.Series(None, index=t.index, dtype=object)

    for detail, grp in candidates.groupby("detail"):
        sub = t[t["detail"] == detail]
        if sub.empty:
            continue
        ref_texts = grp["norm"].tolist()
        codes = grp["product_code"].tolist()
        # dedupe queries (see predict_similarity_batch) -- essential here
        # since embedding is the slow step: real targets have many more
        # rows than unique texts, and re-encoding duplicates would make
        # this infeasible at that scale.
        uniq_queries = sub["norm"].drop_duplicates().tolist()

        ref_vecs = _embed_texts(ref_texts, model_name, cache_name=f"ref_{detail}_{norm_tag}")
        query_vecs = _embed_texts(uniq_queries, model_name)

        sims = query_vecs @ ref_vecs.T
        best_idx = sims.argmax(axis=1)
        best_score = sims[np.arange(len(uniq_queries)), best_idx]
        matched = {q: (codes[i] if s >= score_cutoff else None)
                   for q, i, s in zip(uniq_queries, best_idx, best_score)}
        preds.loc[sub.index] = sub["norm"].map(matched)

    return preds.tolist()


# --- baseline #4: trained classifier (softmax regression, cross-entropy) ---
# Methods 2/3 above are both NEAREST-CANDIDATE matching (cosine/edit-distance
# to the closest reference example) -- neither is a trained classifier
# (a classification head trained with cross-entropy). Precedent papers in our survey that directly compare the two
# (Tan/Tan/Recario 2024: KNN 92.63% beat LSTM 76.55%; Beskorovainyi 2026:
# rule+BoW hit F1 0.99, adding a neural net didn't improve it) both favor
# distance-based over classifier-based, so this baseline isn't here to
# chase a precedent that says classifiers win -- none of our 5 surveyed
# papers show that. It's here so the paper can say "we checked, and our own
# data agrees with precedent" instead of just asserting it.
#
# Representation is held FIXED (same sentence embeddings method 3 uses) so
# that "nearest-candidate distance" vs "trained classifier" is isolated as
# the only variable -- a different embedding model would confound the
# comparison with "different representation," not just "different decision
# rule."
#
# sklearn.linear_model.LogisticRegression is NOT usable on this machine:
# its compiled extension needs OpenMP, which this machine's Smart App
# Control policy blocks (confirmed 2026-10-27, DLL load failure on
# sklearn.utils._openmp_helpers -- same family of problem as torch, see the
# ONNX section above). Multinomial logistic regression (softmax regression
# trained by minimizing cross-entropy) is implemented here by hand with
# plain numpy + scipy.optimize's L-BFGS-B (scipy imports fine on this
# machine) -- mathematically the identical model sklearn would have fit,
# just without the blocked dependency.
#
# Trained PER DETAIL GROUP (like methods 2/3's candidate search), not one
# global classifier across every detail's codes together: methods 2/3 never
# have the opportunity to confuse an item from a different `detail` (their
# search is already scoped that way), so a classifier trained across all
# details at once would face a strictly harder task than 2/3 do and bias
# the comparison against it.
def _fit_softmax_classifier(X, y, n_classes, l2=1.0, max_iter=200):
    """Returns weight matrix W, shape (d+1, n_classes), last row = bias."""
    import numpy as np
    from scipy.optimize import minimize

    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1))])

    def loss_and_grad(w_flat):
        W = w_flat.reshape(d + 1, n_classes)
        logits = Xb @ W
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        nll = -np.log(probs[np.arange(n), y] + 1e-12).mean()
        reg = l2 * (W[:-1] ** 2).sum() / n  # don't regularize the bias row
        grad_probs = probs.copy()
        grad_probs[np.arange(n), y] -= 1
        grad_probs /= n
        grad = Xb.T @ grad_probs
        grad[:-1] += 2 * l2 * W[:-1] / n
        return nll + reg, grad.ravel()

    w0 = np.zeros((d + 1) * n_classes)
    res = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    return res.x.reshape(d + 1, n_classes)


def predict_classifier_batch(test: pd.DataFrame, reference: pd.DataFrame,
                              model_name: str = "jhgan/ko-sroberta-multitask", normalize_fn=None,
                              l2: float = 1.0, max_iter: int = 200):
    """
    Baseline #4 -- see module comment above this function. Always predicts
    something (no score_cutoff/"decline to guess" option the way methods
    2/3 have -- a trained classifier doesn't have an equivalent notion of
    "below threshold," it just picks the highest-probability class), so
    coverage will read ~100% by construction; that's a real structural
    difference from methods 2/3, not an error.
    """
    import numpy as np
    from lib_text_normalize import normalize_product_name

    normalize_fn = normalize_fn or normalize_product_name
    candidates = _reference_candidates(reference, normalize_fn=normalize_fn)
    t = test.copy()
    t["norm"] = t["product"].map(normalize_fn)
    preds = pd.Series(None, index=t.index, dtype=object)

    for detail, grp in candidates.groupby("detail"):
        sub = t[t["detail"] == detail]
        if sub.empty:
            continue
        codes = sorted(grp["product_code"].unique())
        uniq_queries = sub["norm"].drop_duplicates().tolist()

        if len(codes) == 1:
            # only one class ever seen in this detail -- nothing to train,
            # the classifier trivially always predicts it
            matched = {q: codes[0] for q in uniq_queries}
        else:
            code_to_idx = {c: i for i, c in enumerate(codes)}
            y = grp["product_code"].map(code_to_idx).to_numpy()
            X = _embed_texts(grp["norm"].tolist(), model_name, cache_name=f"ref_{detail}_{normalize_fn.__name__}")
            W = _fit_softmax_classifier(X, y, n_classes=len(codes), l2=l2, max_iter=max_iter)

            Xq = _embed_texts(uniq_queries, model_name)
            Xqb = np.hstack([Xq, np.ones((len(Xq), 1))])
            pred_idx = (Xqb @ W).argmax(axis=1)
            matched = {q: codes[i] for q, i in zip(uniq_queries, pred_idx)}

        preds.loc[sub.index] = sub["norm"].map(matched)

    return preds.tolist()


if __name__ == "__main__":
    print("Loading full dataset (15 categories) ...")
    df = load_all()
    print("total rows:", len(df))

    reference, test, pre2021 = build_benchmark(df, test_size=3000)
    print("reference rows:", len(reference), " test rows:", len(test), " pre-2021 (real target) rows:", len(pre2021))

    evaluate(predict_rule_based_batch, reference, test, label="rule_based_exact_match")
