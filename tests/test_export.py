import numpy as np
import pandas as pd

from detector.data.export_variants import build_inputs

EVAL_CFG = {"fpr_budget": 0.01, "length_grid": [20, 40], "mixed_length_seed": 1, "mixed_min_words": 20}
TCFG = {"augmentation_copies": 1, "augmentation_min_words": 20, "augmentation_seed": 0}

def _frame(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        { 
            "text_key": [f"k{i}" for i in range(n)],
            "text": [" ".join(f"w{j}" for j in rng.integers(0, 500, 60)) for _ in range(n)],
            "label": [i % 2 for i in range(n)],
            "split": [["train", "train", "val", "test"][(i // 2) % 4] for i in range(n)]
        }
    )

def test_variants_stay_inside_their_split_and_keep_labels():
    df = _frame()
    out = build_inputs(df, EVAL_CFG, TCFG)

    train_variants = set(out[out.split == "train"].variant)
    eval_variants = set(out[out.split != "train"].variant)
    assert train_variants == {"orig", "aug1"}
    assert eval_variants == {"full", "mixed", "w20", "w40"}

    original = df.set_index("text_key")
    for r in out.itertuples():
        assert r.label == original.loc[r.text_key, "label"]
        assert r.split == original.loc[r.text_key, "split"]