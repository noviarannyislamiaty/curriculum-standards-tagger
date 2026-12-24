"""FastAPI service.  Run:  uvicorn qtagger.api:app --port 8000"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .paths import MODEL_PATH, QUESTIONS_PATH, STANDARDS_PATH
from .pipeline import QuestionTagger
from .standards import Framework


class TagRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=4000)
    k: int = Field(3, ge=1, le=10)


class BatchItem(BaseModel):
    id: str | None = None
    text: str = Field(..., min_length=3, max_length=4000)


class BatchRequest(BaseModel):
    items: list[BatchItem] = Field(..., min_length=1, max_length=1000)
    k: int = Field(3, ge=1, le=10)


@lru_cache(maxsize=1)
def default_tagger() -> QuestionTagger:
    if MODEL_PATH.exists():
        return QuestionTagger.load(MODEL_PATH)
    fw = Framework.load(STANDARDS_PATH)
    return QuestionTagger(fw).fit(pd.read_csv(QUESTIONS_PATH))


def create_app(tagger: QuestionTagger | None = None) -> FastAPI:
    app = FastAPI(title="Exam Question Tagger", version=__version__)
    state = {"tagger": tagger}

    def get() -> QuestionTagger:
        if state["tagger"] is None:
            state["tagger"] = default_tagger()
        return state["tagger"]

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__}

    @app.get("/standards")
    def standards():
        fw = get().framework
        return [{"code": o.code, "grade": o.grade, "subject": o.subject, "title": o.title} for o in fw.objectives]

    @app.post("/tag")
    def tag(req: TagRequest):
        if not req.text.strip():
            raise HTTPException(422, "empty text")
        return get().tag([req.text], k=req.k)[0].to_dict()

    @app.post("/tag/batch")
    def tag_batch(req: BatchRequest):
        res = get().tag([i.text for i in req.items], k=req.k, ids=[i.id for i in req.items])
        items = [r.to_dict() for r in res]
        return {"n": len(items), "n_review": sum(i["needs_review"] for i in items), "items": items}

    return app


app = create_app()
