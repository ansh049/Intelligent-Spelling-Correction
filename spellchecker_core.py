from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Protocol


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    original: str
    replacement: str
    type: str
    model: str
    confidence: float

    def to_dict(self):
        return asdict(self)


class CorrectionModel(Protocol):
    name: str

    def correct(self, text: str) -> str: ...


def character_edits_preserving_text(source: str, corrected: str, model: str) -> list[Edit]:
    matcher = SequenceMatcher(a=source.lower(), b=corrected.lower(), autojunk=False)
    edits = []
    confidence = 0.95 if source == corrected else 0.75
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        edit_type = "insertion" if i1 == i2 else ("deletion" if j1 == j2 else "replacement")
        edits.append(Edit(i1, i2, source[i1:i2], corrected[j1:j2], edit_type, model, confidence))
    return edits


def apply_edits(source: str, edits: list[Edit]) -> str:
    output = []
    cursor = 0
    for edit in sorted(edits, key=lambda item: item.start):
        output.append(source[cursor:edit.start])
        output.append(edit.replacement)
        cursor = edit.end
    output.append(source[cursor:])
    return "".join(output)


class SpellCheckingService:
    def __init__(self, models: list[CorrectionModel]):
        self.models = models

    def correct_all(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if len(text) > 20_000:
            raise ValueError("text exceeds the 20,000 character limit")

        results = []
        for model in self.models:
            corrected = model.correct(text)
            edits = character_edits_preserving_text(text, corrected, model.name)
            results.append({
                "model": model.name,
                "corrected_text": apply_edits(text, edits),
                "edits": [edit.to_dict() for edit in edits],
            })
        return {"input": text, "results": results}
