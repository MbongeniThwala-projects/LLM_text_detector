import json
import os
import joblib

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from detector.models.tfidf import score

MIN_WORDS = 20      # the decision threshold was calibrated on texts of at least this length

class ScoreRequest(BaseModel):
    text: str = Field(min_length=1, max_length=50_000)

class ScoreResponse(BaseModel):
    score: float
    flagged: bool
    threshold: float
    fpr_budget: float
    n_words: int
    run: str

def create_app(model_dir: str | None = None, run: str | None = None) -> FastAPI:
    """Load a saved run and serve it. The threshold comes from the runs meta.json"""
    run = run or os.environ.get("DETECTOR_RUN", "augmented")
    folder = Path(model_dir or os.environ.get("DETECTOR_MODEL_DIR", "models")) / run
    vec, clf = joblib.load(folder / "model.joblib")
    meta = json.loads((folder / "meta.json").read_text())

    app = FastAPI(title="AI text detector", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "run": run, "threshold": meta["threshold"]}

    @app.post("/score", response_model=ScoreResponse)
    def score_text(req: ScoreRequest) -> ScoreResponse:
        n_words = len(req.text.split())
        if n_words < MIN_WORDS:
            raise HTTPException(422, f"Texr has {n_words} words; at least {MIN_WORDS} are needed.")
        s = float(score(vec, clf, [req.text])[0])
        return ScoreResponse(
            score=s,
            flagged=s > meta["threshold"],
            threshold=meta["threshold"],
            fpr_budget=meta["fpr_budget"],
            n_words=n_words,
            run=run
        )
    return app