import re
import numpy as np
import pandas as pd

_WORD = re.compile(r"\S+")

FEATURES = ["mean_nll", "std_nll", "p90_nll", "top1_frac", "mean_entropy", "nll_minus_entropy"]

def prefix_token_count(text: str, token_starts, n_words: int) -> int:
    ends = [m.end() for m in _WORD.finditer(text)]
    if not ends:
        return 0
    cutoff = ends[min(n_words, len(ends)) - 1]
    return int(np.searchsorted(np.asarray(token_starts), cutoff, side="left"))

def prefix_features(nll, entropy, top1, K: int) -> list[float]:
    """summary stats over the disrt kk tokens"""
    k = int(np.clip(k, 1, len(nll)))
    x, e, t = np.asarray(nll[:k]), np.asarray(entropy[:k]), np.asarray(top1[:k])
    return [
        float(x.mean()),
        float(x.std()),
        float(np.quantile(x, .9)),
        float(t.mean()),
        float(e.mean()),
        float(x.mean() - e.mean()),
    ]

def index_tokens(tokens: pd.DataFrame) -> dict:
    """text_key -> (token_starts, nll, entropy, top1) arrays, for fast lookup"""
    return {
        r.text_key: (r.token_start, r.nll, r.entropy, r.top1)
        for r in tokens.itertuples(index=False)
    }

def build_features(index: dict, originals, text_keys, n_words=None) -> pd.DataFrame:
    rows = []
    for i, key in enumerate(text_keys):
        starts, nll, ent, top1 = index[key]
        if n_words in None:
            k = len(nll)
        else:
            k = prefix_token_count(originals[key], starts, int(n_words[i]))
        rows.append(prefix_features(nll, ent, top1, k))
    return pd.DataFrame(rows, column=FEATURES)