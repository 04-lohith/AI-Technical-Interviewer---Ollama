"""
judge.py

Two final-stage LLM components:
1. Final Judge — scores the candidate's overall interview performance
2. Interview Self-Judge — evaluates the quality of the interview itself

Both use temperature=0.0 for consistent, deterministic final assessments.
"""

from pathlib import Path

from pydantic import ValidationError

from llm.ollama_client import generate_json_response
from models.schemas import (
    AnswerEvaluation,
    CandidateProfile,
    FinalReport,
    InterviewQualityReport,
)

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def _load_prompt(filename: str) -> str:
    path = PROMPTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found: {path}")
    return path.read_text().strip()


def _build_transcript(
    question_history: list[str],
    answer_history: list[str],
    evaluations: list[AnswerEvaluation],
) -> str:
    """Format the full interview transcript for the judge."""
    lines = []
    for i, (q, a) in enumerate(zip(question_history, answer_history), 1):
        lines.append(f"Q{i}: {q}")
        lines.append(f"A{i}: {a}")
        if i <= len(evaluations):
            ev = evaluations[i - 1]
            lines.append(
                f"[Eval: correctness={ev.correctness}/10, "
                f"depth={ev.technical_depth}/10, "
                f"correct={ev.is_correct}, "
                f"missing={ev.missing_concepts}]"
            )
        lines.append("")
    return "\n".join(lines)


# -------------------------------------------------------------------
# Final Candidate Judge
# -------------------------------------------------------------------

def judge_interview(
    profile: CandidateProfile,
    question_history: list[str],
    answer_history: list[str],
    evaluations: list[AnswerEvaluation],
) -> FinalReport:
    """
    Produce the final candidate report based on the complete interview.

    Temperature=0.0: Final hiring recommendations must be consistent.
    """
    system_prompt = _load_prompt("judge.txt")

    profile_summary = (
        f"Name: {profile.name}\n"
        f"Technical domains: {', '.join(profile.technical_domains)}\n"
        f"Skills: {', '.join(profile.skills[:15])}\n"
        f"Projects: {', '.join(p.name for p in profile.projects)}\n"
        f"Experience: {'; '.join(profile.experience[:3])}"
    )

    transcript = _build_transcript(question_history, answer_history, evaluations)

    user_prompt = (
        f"CANDIDATE PROFILE:\n{profile_summary}\n\n"
        f"COMPLETE INTERVIEW TRANSCRIPT WITH EVALUATIONS:\n{transcript}\n\n"
        f"Produce the final candidate assessment."
    )

    raw = generate_json_response(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
    )

    try:
        return FinalReport(**raw)
    except ValidationError as e:
        raise ValueError(f"Final judge returned invalid data:\n{e}") from e


# -------------------------------------------------------------------
# Interview Self-Judge (evaluates interview quality, not candidate)
# -------------------------------------------------------------------

def self_evaluate_interview(
    profile: CandidateProfile,
    question_history: list[str],
    answer_history: list[str],
) -> InterviewQualityReport:
    """
    Evaluate the quality of the interview itself.

    This demonstrates the self-evaluation concept:
    after the interview, we use the LLM to critique whether
    the interview was well-conducted.

    Temperature=0.0 for consistent quality assessment.
    """
    system_prompt = _load_prompt("self_judge.txt")

    profile_summary = (
        f"Candidate: {profile.name}\n"
        f"Resume skills: {', '.join(profile.skills[:15])}\n"
        f"Projects in resume: {', '.join(p.name for p in profile.projects)}\n"
        f"Experience: {'; '.join(profile.experience[:3])}"
    )

    transcript_lines = []
    for i, (q, a) in enumerate(zip(question_history, answer_history), 1):
        transcript_lines.append(f"Q{i}: {q}\nA{i}: {a}")
    transcript = "\n\n".join(transcript_lines)

    user_prompt = (
        f"CANDIDATE'S RESUME PROFILE:\n{profile_summary}\n\n"
        f"INTERVIEW TRANSCRIPT:\n{transcript}\n\n"
        f"Evaluate the quality of this interview."
    )

    raw = generate_json_response(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
    )

    try:
        return InterviewQualityReport(**raw)
    except ValidationError as e:
        raise ValueError(f"Self-evaluation returned invalid data:\n{e}") from e
