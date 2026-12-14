from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from compare_models import build_resources, get_models
from spellchecker_core import SpellCheckingService


class CorrectionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20_000)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Intelligent Spelling Correction API",
        version="1.0.0",
        description="Spelling, split-word, merge-word, punctuation, and context-aware corrections.",
    )
    _, vocab, freqs, corpus, bigram, trigram = build_resources()
    service = SpellCheckingService(get_models(vocab, freqs, corpus, bigram, trigram))

    @app.get("/health")
    def health():
        return {"status": "ok", "models": len(service.models)}

    @app.post("/v1/correct")
    def correct(request: CorrectionRequest):
        try:
            return service.correct_all(request.text)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


app = create_app()
