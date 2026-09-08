"""
schemas.py

All Pydantic models for the application.

Why Pydantic:
- Validates LLM output before it touches application logic
- Makes data shapes explicit and self-documenting
- Fails loudly when the model returns garbage, enabling retry logic
"""

from pydantic import BaseModel, Field


# -------------------------------------------------------------------
# Resume Analysis
# -------------------------------------------------------------------

class Project(BaseModel):
    name: str
    description: str
    technologies: list[str]
    claims: list[str]          # What the candidate explicitly claimed
    likely_depth: str          # "shallow" | "moderate" | "deep"


class CandidateProfile(BaseModel):
    name: str
    education: list[str]
    skills: list[str]
    projects: list[Project]
    experience: list[str]
    certifications: list[str]
    technical_domains: list[str]    # e.g. ["Machine Learning", "Backend", "DevOps"]
    interview_priorities: list[str] # Ranked areas to probe


# -------------------------------------------------------------------
# Interview Planning
# NOTE: InterviewPlan is now a lightweight COVERAGE GUIDE only.
# Questions are NOT pre-generated — they are created adaptively
# one at a time during the interview based on candidate responses.
# -------------------------------------------------------------------

class InterviewPlan(BaseModel):
    projects_to_cover: list[str]   # All project names, ordered by priority (most important first)
    topics_to_cover: list[str]     # Technical domains / concepts to test
    primary_tech_domain: str       # The candidate's main domain (e.g. "Machine Learning")


# -------------------------------------------------------------------
# Answer Evaluation
# -------------------------------------------------------------------

class AnswerEvaluation(BaseModel):
    correctness: int = Field(..., ge=0, le=10, description="0-10")
    technical_depth: int = Field(..., ge=0, le=10, description="0-10")
    clarity: int = Field(..., ge=0, le=10, description="0-10")
    confidence: float = Field(..., ge=0.0, le=1.0, description="0.0-1.0")
    is_correct: bool
    missing_concepts: list[str]
    reasoning_quality: str        # "poor" | "adequate" | "good" | "excellent"
    should_follow_up: bool
    follow_up_reason: str


# -------------------------------------------------------------------
# Final Report
# -------------------------------------------------------------------

class FinalReport(BaseModel):
    overall_score: int = Field(..., ge=0, le=10)
    technical_knowledge: int = Field(..., ge=0, le=10)
    project_understanding: int = Field(..., ge=0, le=10)
    problem_solving: int = Field(..., ge=0, le=10)
    communication: int = Field(..., ge=0, le=10)
    technical_depth: int = Field(..., ge=0, le=10)
    strengths: list[str]
    weaknesses: list[str]
    recommended_topics: list[str]
    recommendation: str           # "Strong Hire" | "Hire" | "Borderline" | "No Hire"
    confidence: float = Field(..., ge=0.0, le=1.0)


# -------------------------------------------------------------------
# Interview Self-Evaluation
# -------------------------------------------------------------------

class InterviewQualityReport(BaseModel):
    interview_quality: float = Field(..., ge=0.0, le=10.0)
    resume_grounding: float = Field(..., ge=0.0, le=10.0)
    question_relevance: float = Field(..., ge=0.0, le=10.0)
    difficulty_adaptation: float = Field(..., ge=0.0, le=10.0)
    follow_up_quality: float = Field(..., ge=0.0, le=10.0)
    repeated_questions: int
    hallucinated_resume_claims: int
    issues: list[str]
    recommendations: list[str]
