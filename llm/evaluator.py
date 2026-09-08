"""
evaluator.py

Evaluates a candidate's answer to a single interview question.

Temperature: 0.0 — we want consistent, repeatable evaluations.
Variability in evaluation scores is noise, not signal.
"""

from pathlib import Path

from pydantic import ValidationError

from llm.ollama_client import generate_json_response
from models.schemas import AnswerEvaluation, CandidateProfile

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def evaluate_answer(
    question: str,
    answer: str,
    profile: CandidateProfile,
) -> AnswerEvaluation:
    """
    Evaluate a candidate answer against the question and their profile context.

    Returns a structured AnswerEvaluation that drives adaptive interview decisions.

    Why temperature=0.0:
      Evaluation must be consistent. If we run the same Q+A twice, we should
      get the same score. High temperature here would make evaluation noisy
      and undermine the adaptive loop.
    """
    system_prompt = _load_prompt("evaluator.txt")

    user_prompt = (
        f"CANDIDATE BACKGROUND:\n"
        f"Skills: {', '.join(profile.skills[:10])}\n"
        f"Technical domains: {', '.join(profile.technical_domains)}\n\n"
        f"QUESTION ASKED:\n{question}\n\n"
        f"CANDIDATE'S ANSWER:\n{answer if answer.strip() else '[No answer provided]'}\n\n"
        f"Evaluate this answer."
    )

    raw = generate_json_response(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,  # Deterministic evaluation
    )

    try:
        return AnswerEvaluation(**raw)
    except ValidationError as e:
        raise ValueError(f"Answer evaluation returned invalid data:\n{e}") from e


def _load_prompt(filename: str) -> str:
    path = PROMPTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found: {path}")
    return path.read_text().strip()


def summarize_evaluation(evaluation: AnswerEvaluation) -> str:
    """
    Create a brief human-readable summary of an evaluation for the interviewer prompt.
    We never expose raw scores to the candidate — this is for internal prompt context only.
    """
    parts = []
    if evaluation.is_correct:
        parts.append(f"Answer was correct (depth: {evaluation.technical_depth}/10)")
    else:
        parts.append(f"Answer had issues (correctness: {evaluation.correctness}/10)")

    if evaluation.missing_concepts:
        parts.append(f"Missing: {', '.join(evaluation.missing_concepts[:3])}")

    if evaluation.should_follow_up:
        parts.append(f"Follow-up needed: {evaluation.follow_up_reason}")

    return ". ".join(parts)
