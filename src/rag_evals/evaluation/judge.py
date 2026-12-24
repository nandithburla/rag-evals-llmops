"""LLM-as-judge metrics for things string matching can't check.

  faithfulness  share of the answer's factual claims that the retrieved passages support
                (low = the model added facts that are not in the documents = hallucination)
  correctness   does the answer agree with the reference answer? 1 / 0.5 / 0

Judges ask for JSON and parse it defensively: small models sometimes wrap JSON in text.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from rag_evals.llm import LLMClient

FAITHFULNESS_PROMPT = """You check whether an answer is supported by source passages.

PASSAGES:
{context}

ANSWER:
{answer}

List every factual claim in the ANSWER (ignore citation markers like [1] and polite
phrases).
For each claim decide if the PASSAGES clearly support it. A claim with a different number,
condition or exception than the passages is NOT supported.
Reply with JSON only: {{"claims": [{{"claim": "...", "supported": true}}]}}
If the answer makes no factual claims (for example it says it does not know),
reply {{"claims": []}}."""

CORRECTNESS_PROMPT = """You grade a customer-support answer against a reference answer.

QUESTION: {question}
REFERENCE ANSWER: {reference}
ANSWER TO GRADE: {answer}

Score 1 if the answer contains the key facts of the reference and nothing that contradicts it.
Score 0.5 if it is partly right (some key facts missing, or vague where the reference is exact).
Score 0 if it is wrong, contradicts the reference, or does not answer.
Extra correct details are fine. Ignore citation markers like [1].
Reply with JSON only: {{"score": 1, "reason": "one short sentence"}}"""


def parse_json_object(text: str) -> dict[str, Any]:
    """First JSON object found in the text, or {} if there is none."""
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            value = json.loads(match.group(0))
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


@dataclass(frozen=True)
class JudgeResult:
    score: float | None  # None = the judge's reply could not be parsed
    detail: Any


class Judge:
    def __init__(self, llm: LLMClient, model: str | None = None):
        self.llm = llm
        self.model = model

    def _ask(self, prompt: str) -> dict[str, Any]:
        response = self.llm.complete(
            [{"role": "user", "content": prompt}], json_mode=True, model=self.model
        )
        return parse_json_object(response.text)

    def faithfulness(self, answer: str, context: str) -> JudgeResult:
        data = self._ask(FAITHFULNESS_PROMPT.format(context=context, answer=answer))
        claims = data.get("claims")
        if not isinstance(claims, list):
            return JudgeResult(None, data)
        if not claims:
            return JudgeResult(1.0, [])
        supported = sum(1 for c in claims if isinstance(c, dict) and c.get("supported") is True)
        unsupported = [
            c.get("claim") for c in claims if isinstance(c, dict) and not c.get("supported")
        ]
        return JudgeResult(round(supported / len(claims), 4), unsupported)

    def correctness(self, question: str, reference: str, answer: str) -> JudgeResult:
        data = self._ask(
            CORRECTNESS_PROMPT.format(question=question, reference=reference, answer=answer)
        )
        try:
            raw = float(data["score"])
        except (KeyError, TypeError, ValueError):
            return JudgeResult(None, data)
        score = min((0.0, 0.5, 1.0), key=lambda allowed: abs(allowed - raw))  # snap to the scale
        return JudgeResult(score, data.get("reason", ""))
