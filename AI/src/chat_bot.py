from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import PATHS
from .data_loader import load_json


@dataclass(frozen=True)
class ChatAnswer:
    answer: str
    confidence: float
    matched_id: Optional[str] = None


class OfflineChatBot:
    def __init__(self):
        self._kb: list[dict[str, Any]] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._matrix = None

    def load(self) -> None:
        self._kb = load_json(PATHS.knowledge_base_json)
        questions = [str(x.get("question", "")) for x in self._kb]
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(questions)

    def _format_scan_context(self, scan_result: Optional[dict[str, Any]]) -> str:
        if not scan_result:
            return ""
        repairs = scan_result.get("repairs", [])[:3]
        if not repairs:
            return ""
        lines = ["Your scan suggests these priority repairs:"]
        for r in repairs:
            lines.append(f"- {r['part']}: {r['damage_type']} ({r['priority']})")
        return "\n".join(lines)

    def answer(self, message: str, scan_result: Optional[dict[str, Any]] = None) -> ChatAnswer:
        if not message.strip():
            return ChatAnswer(answer="Ask a question about repairs, damage types, or OBD-II codes.", confidence=0.0)

        if not self._kb or self._vectorizer is None or self._matrix is None:
            # If knowledge base isn't loaded, degrade gracefully.
            return ChatAnswer(
                answer="Chat knowledge base not loaded yet. Try again, or use the OBD-II tab for code guidance.",
                confidence=0.0,
            )

        vec = self._vectorizer.transform([message])
        sims = cosine_similarity(vec, self._matrix).squeeze(0)
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx]) if sims.size else 0.0

        if best_score < 0.08:
            scan_context = self._format_scan_context(scan_result)
            if scan_context:
                return ChatAnswer(
                    answer=(
                        f"I couldn't find an exact FAQ match. {scan_context}\n"
                        "If you have an OBD-II code, use the OBD-II tab for a more direct answer."
                    ),
                    confidence=best_score,
                    matched_id=None,
                )
            return ChatAnswer(
                answer="I couldn't find an exact FAQ match. If you share an OBD-II DTC code, I can give more specific guidance.",
                confidence=best_score,
                matched_id=None,
            )

        entry = self._kb[best_idx]
        ans = str(entry.get("answer", "")).strip()
        matched_id = entry.get("id")
        scan_context = self._format_scan_context(scan_result)
        if scan_context and "Your scan suggests" not in ans:
            ans = f"{ans}\n\n{scan_context}"
        return ChatAnswer(answer=ans, confidence=best_score, matched_id=matched_id)

