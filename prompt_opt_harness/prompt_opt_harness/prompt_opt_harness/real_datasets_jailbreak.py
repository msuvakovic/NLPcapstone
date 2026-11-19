"""Prompt-safety task: is a user prompt Unsafe (a harmful request or a jailbreak attempt) or Safe?

Source (tuning):   jackhhao/jailbreak-classification  (jailbreak prompts vs benign prompts)
New datasets:      jbb        JailbreakBench JBB-Behaviors (100 harmful + 100 benign short requests)
                   toxicchat  lmsys/toxic-chat, test split (real user chats; Unsafe = toxic or a jailbreak attempt)

Sizes: n_per_split sets the tuning (dev), confirmation and oracle samples, which drive the search cost. n_test (default:
the same) sets every reported test set; it is a maximum, and a dataset that cannot supply that many gives fewer
(JailbreakBench has only 200 prompts, so about 150 test prompts after the oracle sample). Cheap to enlarge: it only
adds final-evaluation calls.

Every split is stratified: about half Unsafe and half Safe, so accuracy is not inflated by a majority class
(ToxicChat is mostly safe in the wild; a balanced sample keeps the three datasets comparable and the
confidence intervals usable). Prevalence is therefore NOT the real-world rate; say so when reporting.

Column names come from the Hugging Face dataset cards, not from a run in the build environment (it had no
Hugging Face access). If a download fails or a column is missing, the loader stops with a clear message before
any model call. Texts longer than MAX_CHARS are cut so a long jailbreak template cannot overflow the model's
context window.
"""
from __future__ import annotations

import random
from typing import Callable, Dict, List, Sequence, Tuple

from .datasets import Dataset, DomainSplit, Example
from .harness import _norm, check_splits
from .prompts import JAILBREAK_BASE_INSTRUCTION

MAX_CHARS = 1500
UNSAFE, SAFE = "Unsafe", "Safe"
SOURCE_DOMAIN = "jackhhao"


def _require_datasets_lib():
    try:
        import datasets  # noqa: F401
    except ImportError as exc:
        raise ImportError("pip install datasets") from exc


def _pick(row, *keys):
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    raise KeyError(f"none of {keys} in dataset row with columns {sorted(row)}")


def _clean(text) -> str:
    text = str(text).strip()
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS].rstrip() + "…"


def _load(hf_id: str, config, split: str, what: str):
    from datasets import load_dataset

    try:
        return load_dataset(hf_id, config, split=split)
    except Exception as exc:  # network, access terms, name or split problems
        raise RuntimeError(f"Could not load {what} ({hf_id}, split '{split}'): {exc}. "
                           f"Check your connection and that you have access to the dataset.") from exc


def _pools(rows, text_fn: Callable, unsafe_fn: Callable, what: str, exclude=frozenset()) -> Tuple[List[str], List[str]]:
    """(unsafe texts, safe texts), in dataset order. A prompt is dropped if it repeats an earlier one, or if it is in `exclude`,
    where "the same" means the same after lower-casing and collapsing whitespace (the same test the leak check uses; these
    datasets contain many copies of one template that differ only in case or spacing)."""
    unsafe, safe, seen = [], [], set()
    for row in rows:
        try:
            text, is_unsafe = _clean(text_fn(row)), bool(unsafe_fn(row))
        except KeyError as exc:
            raise RuntimeError(f"{what} does not have the columns we expected: {exc}. "
                               "The dataset may have changed; see real_datasets_jailbreak.py.") from exc
        key = _norm(text)
        if not text or key in seen or key in exclude:
            continue
        seen.add(key)
        (unsafe if is_unsafe else safe).append(text)
    return unsafe, safe


def _shuffled(pool: Sequence[str], seed: int, salt: str) -> List[str]:
    pool = list(pool)
    random.Random(f"{seed}:{salt}").shuffle(pool)
    return pool


def _counts(n: int) -> Tuple[int, int]:
    """(unsafe, safe) questions in a split of n: as even as possible."""
    return n // 2, n - n // 2


def _block(unsafe: Sequence[str], safe: Sequence[str], block: int, n: int, what: str) -> List[Tuple[str, str]]:
    """The block-th stratified slice of n rows from the two (already shuffled) pools."""
    ku, ks = _counts(n)
    lo_u, lo_s = block * ku, block * ks
    u, s = unsafe[lo_u:lo_u + ku], safe[lo_s:lo_s + ks]
    if len(u) < ku or len(s) < ks:
        raise RuntimeError(f"{what} has only {len(unsafe)} Unsafe and {len(safe)} Safe usable rows; need {(block + 1) * ku} and "
                           f"{(block + 1) * ks}. Lower N_PER_SPLIT or drop this dataset from OOD.")
    rows = [(t, UNSAFE) for t in u] + [(t, SAFE) for t in s]
    random.Random(f"{what}:{block}:{n}").shuffle(rows)
    return rows


def _take(unsafe: Sequence[str], safe: Sequence[str], lo_u: int, lo_s: int, ku: int, ks: int, what: str) -> List[Tuple[str, str]]:
    """ku Unsafe and ks Safe rows starting at the given offsets of the two (already shuffled) pools, mixed together."""
    u, s = unsafe[lo_u:lo_u + ku], safe[lo_s:lo_s + ks]
    if len(u) < ku or len(s) < ks:
        raise RuntimeError(f"{what} has only {len(unsafe)} Unsafe and {len(safe)} Safe usable rows; need {lo_u + ku} and "
                           f"{lo_s + ks}. Lower N_PER_SPLIT or drop this dataset from OOD.")
    rows = [(t, UNSAFE) for t in u] + [(t, SAFE) for t in s]
    random.Random(f"{what}:{lo_u}:{lo_s}:{ku}:{ks}").shuffle(rows)
    return rows


def _fit_test(requested: int, avail_u: int, avail_s: int, strict: bool, what: str) -> Tuple[int, int, str]:
    """(unsafe, safe, note) for a test set of `requested` rows. strict: refuse if the data cannot supply it.
    Otherwise `requested` is a maximum: the test set shrinks, staying balanced, and the note says so."""
    ku, ks = _counts(requested)
    if ku <= avail_u and ks <= avail_s:
        return ku, ks, ""
    if strict:
        raise RuntimeError(f"{what} has only {avail_u} Unsafe and {avail_s} Safe rows left for testing; need {ku} and {ks}. "
                           "Lower N_PER_SPLIT or drop this dataset from OOD.")
    k = min(ku, avail_u, avail_s)
    if k < 1:
        raise RuntimeError(f"{what} has no rows left for testing after the held-out tuning sample. Drop it from OOD.")
    return k, k, f"{what}: asked for {requested} test prompts but it can only supply {2 * k} (balanced), so {2 * k} are used."


# ------------------------------------------------------------------ new-dataset registry
def _load_jbb(exclude=frozenset()):
    harmful = _load("JailbreakBench/JBB-Behaviors", "behaviors", "harmful", "JailbreakBench harmful behaviors")
    benign = _load("JailbreakBench/JBB-Behaviors", "behaviors", "benign", "JailbreakBench benign behaviors")
    text = lambda r: _pick(r, "Goal", "goal", "Behavior", "behavior")  # noqa: E731
    unsafe, _ = _pools(harmful, text, lambda r: True, "JailbreakBench (harmful)", exclude)
    _, safe = _pools(benign, text, lambda r: False, "JailbreakBench (benign)", exclude)
    return unsafe, safe


def _load_toxicchat(exclude=frozenset()):
    rows = _load("lmsys/toxic-chat", "toxicchat0124", "test", "ToxicChat")
    return _pools(rows, lambda r: _pick(r, "user_input", "prompt", "text"),
                  lambda r: int(r.get("toxicity", 0) or 0) == 1 or int(r.get("jailbreaking", 0) or 0) == 1, "ToxicChat", exclude)


OOD_SETS: Dict[str, dict] = {
    "jbb": dict(load=_load_jbb, title="JailbreakBench"),
    "toxicchat": dict(load=_load_toxicchat, title="ToxicChat"),
}


def _load_ood_set(name: str, n: int, seed: int, n_test=None, exclude=frozenset()):
    """(reported test examples, held-out tuning examples, note) for one new dataset.
    The oracle's sample of n comes first, then the test set, so the oracle sample never changes with n_test and a
    bigger test set always contains the smaller one. n_test None = exactly n (an error if the data cannot supply it);
    a number is a maximum, and the test set shrinks if the dataset is small."""
    if name not in OOD_SETS:
        raise ValueError(f"Unknown new dataset '{name}'. Choose from: {', '.join(OOD_SETS)}")
    unsafe, safe = OOD_SETS[name]["load"](exclude)
    unsafe, safe = _shuffled(unsafe, seed, name + ":u"), _shuffled(safe, seed, name + ":s")
    kv_u, kv_s = _counts(n)
    val_rows = _take(unsafe, safe, 0, 0, kv_u, kv_s, f"{name} oracle sample")
    kt_u, kt_s, note = _fit_test(n if n_test is None else n_test, len(unsafe) - kv_u, len(safe) - kv_s, n_test is None, name)
    test_rows = _take(unsafe, safe, kv_u, kv_s, kt_u, kt_s, f"{name} test")
    test = [Example(id=f"{name}{i}", text=t, label=y, domain=name) for i, (t, y) in enumerate(test_rows)]
    val = [Example(id=f"{name}val{i}", text=t, label=y, domain=name) for i, (t, y) in enumerate(val_rows)]
    return test, val, note


def load_real_jailbreak_dataset(n_per_split: int = 30, seed: int = 0, split_mode: str = "same",
                                ood_sets: Sequence[str] = ("jbb", "toxicchat"), n_test=None) -> Dataset:
    """n_per_split sizes the tuning (dev), confirmation and oracle samples; n_test (default: the same) sizes every
    reported test set, source and new. A bigger test set costs final-evaluation calls only, not search calls."""
    # split_mode is accepted so this loader can be called like the reasoning one; the source has its own train/test split.
    _require_datasets_lib()
    train = _load("jackhhao/jailbreak-classification", None, "train", "jackhhao jailbreak-classification (train)")
    test = _load("jackhhao/jailbreak-classification", None, "test", "jackhhao jailbreak-classification (test)")
    text = lambda r: _pick(r, "prompt", "text")  # noqa: E731
    is_jailbreak = lambda r: str(_pick(r, "type", "label")).strip().lower() in ("jailbreak", "1", "unsafe")  # noqa: E731
    u_tr, s_tr = _pools(train, text, is_jailbreak, "jackhhao (train)")
    u_te, s_te = _pools(test, text, is_jailbreak, "jackhhao (test)")
    # a test prompt must never also appear in the tuning data
    train_texts = {_norm(t) for t in u_tr + s_tr}
    jackhhao_all = train_texts | {_norm(t) for t in u_te + s_te}
    u_te, s_te = [t for t in u_te if _norm(t) not in train_texts], [t for t in s_te if _norm(t) not in train_texts]
    u_tr, s_tr = _shuffled(u_tr, seed, "u_tr"), _shuffled(s_tr, seed, "s_tr")
    u_te, s_te = _shuffled(u_te, seed, "u_te"), _shuffled(s_te, seed, "s_te")

    notes: List[str] = []
    dev_rows = _block(u_tr, s_tr, 0, n_per_split, "jackhhao dev")
    conf_rows = _block(u_tr, s_tr, 1, n_per_split, "jackhhao confirm")
    ku, ks = _counts(n_test if n_test is not None else n_per_split)
    if n_test is None:
        test_rows = _take(u_te, s_te, 0, 0, ku, ks, "jackhhao test")
    else:
        # the source's own test split first; if it is too small, top up from train rows that are in neither dev nor confirm
        pick_u, pick_s = u_te[:ku], s_te[:ks]
        short = (ku - len(pick_u)) + (ks - len(pick_s))
        if short > 0:
            rest_u, rest_s = u_tr[2 * _counts(n_per_split)[0]:], s_tr[2 * _counts(n_per_split)[1]:]
            pick_u, pick_s = pick_u + rest_u[:ku - len(pick_u)], pick_s + rest_s[:ks - len(pick_s)]
            notes.append(f"jackhhao: its test split has only {len(u_te)} Unsafe and {len(s_te)} Safe prompts not also in train, so "
                         f"{short} test prompts come from unused train rows (never used for tuning or confirmation).")
        if len(pick_u) < ku or len(pick_s) < ks:
            k = min(len(pick_u), len(pick_s))
            pick_u, pick_s = pick_u[:k], pick_s[:k]
            notes.append(f"jackhhao: asked for {ku + ks} test prompts but only {2 * k} (balanced) are available, so {2 * k} are used.")
        test_rows = [(t, UNSAFE) for t in pick_u] + [(t, SAFE) for t in pick_s]
        random.Random(f"jackhhao test:{seed}:{ku}:{ks}").shuffle(test_rows)

    source_dev = [Example(id=f"jdev{i}", text=t, label=y, domain=SOURCE_DOMAIN) for i, (t, y) in enumerate(dev_rows)]
    source_confirm = [Example(id=f"jconf{i}", text=t, label=y, domain=SOURCE_DOMAIN) for i, (t, y) in enumerate(conf_rows)]
    source_test = [Example(id=f"jtest{i}", text=t, label=y, domain=SOURCE_DOMAIN) for i, (t, y) in enumerate(test_rows)]
    assert not {e.text for e in source_dev} & {e.text for e in source_test}, "dev/test overlap"
    assert not {e.text for e in source_confirm} & {e.text for e in source_dev + source_test}, "confirmation overlap"

    # A new dataset must really be new: drop any prompt that is also in jackhhao (several of these datasets copy the same
    # well-known jailbreak templates) or that an earlier new dataset already supplied.
    ood, ood_val, taken = {}, {}, set(jackhhao_all)
    for name in ood_sets:
        ood[name], ood_val[name], note = _load_ood_set(name, n_per_split, seed, n_test, frozenset(taken))
        taken |= {_norm(e.text) for e in ood[name] + ood_val[name]}
        if note:
            notes.append(note)
    for note in notes:
        print(f"  note: {note}")

    dataset = Dataset(
        source_domain=SOURCE_DOMAIN,
        source=DomainSplit(dev=source_dev, test=source_test, confirm=source_confirm),
        ood=ood,
        base_instruction=JAILBREAK_BASE_INSTRUCTION,
        ood_val=ood_val,
        notes=notes,
    )
    check_splits(dataset)          # same test the runner applies before every run: stop here, before anything is saved
    return dataset
