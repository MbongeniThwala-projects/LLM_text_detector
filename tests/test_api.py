import json
import joblib
import numpy as np
import pandas as pd

from fastapi.testclient import TestClient

from detector.api import create_app
from detector.train import train_run

RUN_CFG = {
    "ngram_range": [1, 2],
    "min_df": 1,
    "sublinear_tf": True,
    "C": 10,
    "augmentation_copies": 0,
    "augmentation_min_words": 20,
    "augmentation_seed": 0
}
EVAL_CFG = {
    "fpr_budget": 0.05,
    "length_grad": [20],
    "mixed_length_seed": 1,
    "mixed_min_words": 20
}

def _save_run(folder, threshold):
    rng = np.random.default_rng(0)
    human, ai = [f"h{i}" for i in range(50)], [f"a{i}" for i in range(50)]
    rows = [
        {
            "text": " ".join(rng.choice(ai if i % 2 else human, 60)),
            "label": i % 2,
            "split": ["train", "train", "val", "test"][(i // 2) % 4]
        }
        for i in range(200)
    ]
    model, meta = train_run(pd.DataFrame(rows), RUN_CFG, EVAL_CFG)
    meta["threshold"] = threshold
    (folder / "t").mkdir()
    joblib.dump(model, folder / "t" / "model.joblib")
    (folder / "t" / "meta.json").write_text(json.dumps(meta))
    return " ".join(rng.choice(ai, 60))

def test_api_uses_saved_threshold_rejects_short_text(tmp_path):
    for threshold, expected in ((2.0, False), (-1.0, True)): 
        folder = tmp_path / str(threshold)
        folder.mkdir()
        ai_text = _save_run(folder, threshold)
        client = TestClient(create_app(model_dir=str(folder), run="t"))
        body = client.post("/score", json={"text": ai_text}).json()
        assert body["flagged"] is expected
        assert body["threshold"] == threshold

    short = client.post("/score", json={"text": "far too short to judge"})
    assert short.status_code == 422

    