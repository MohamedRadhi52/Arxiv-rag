# Chargement du jeu de questions-réponses utilisé pour l'évaluation.
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from src.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

REFERENCE_DATASET_PATH = PROJECT_ROOT / "eval" / "reference_qa.json"


class ReferenceQuestion(BaseModel):
    question: str
    ground_truth: str = Field(..., min_length=1)
    ground_truth_arxiv_ids: list[str] = Field(default_factory=list)
    domain: Optional[str] = None
    difficulty: Optional[str] = None


def load_reference_dataset(
    path: Path | str = REFERENCE_DATASET_PATH,
    limit: Optional[int] = None,
) -> list[ReferenceQuestion]:
    # Charge le dataset JSON, au format {"questions": [...]} ou liste simple.
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Jeu de référence introuvable : {path}. Voir eval/README.md."
        )

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    questions_raw = raw.get("questions", []) if isinstance(raw, dict) else raw
    questions = [ReferenceQuestion(**q) for q in questions_raw]

    if limit is not None:
        questions = questions[:limit]

    logger.info("%d questions de référence chargées depuis %s", len(questions), path)
    return questions
