"""
interviewer.py

Three responsibilities:
1. analyze_resume()         → CandidateProfile
2. plan_interview()         → InterviewPlan  (coverage guide only — NO pre-generated questions)
3. generate_next_question() → str  (adaptive, generates ONE question at a time)

WHY this design:
  Questions are NOT generated upfront. Each question is generated on-the-fly
  based on what the candidate actually said in their previous answer.
  This enables true adaptive interviewing where:
    - A strong answer → harder follow-up or move to next project
    - A weak answer   → probe the gap before moving on
    - Coverage tracking ensures ALL projects get explored

Interview round structure (fixed):
  Round 1 — Introduction      : Fixed question ("Tell me about yourself")
  Round 2 — Project Deep Dive : Adaptive, covers projects_to_cover[0]
  Round 3 — Project/Technical : Adaptive, covers projects_to_cover[1] or conceptual topic
  Round 4 — Behavioral        : Adaptive STAR-format situational question

Temperature choices:
  resume_analyzer  : 0.0  — faithful, deterministic extraction
  interview_planner: 0.0  — consistent, reproducible coverage plan
  next_question    : 0.5  — natural variation in phrasing, but grounded
"""

from pathlib import Path

from pydantic import ValidationError

from llm.ollama_client import generate_json_response, generate_response
from models.schemas import CandidateProfile, InterviewPlan

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"

# Round metadata — defines the PURPOSE of each round, not the question text
INTERVIEW_ROUNDS = [
    {
        "index": 0,
        "name": "Introduction",
        "purpose": "Understand the candidate's overall background and what motivates them.",
        "fixed": True,
        "fixed_question": (
            "Let's start with a quick introduction — tell me about yourself, "
            "your background, and what you've been most excited to work on recently."
        ),
    },
    {
        "index": 1,
        "name": "Resume Deep Dive",
        "purpose": "Deep probe of the candidate's primary project — architecture, decisions, challenges, results.",
        "fixed": False,
    },
    {
        "index": 2,
        "name": "Technical Deep Dive",
        "purpose": (
            "Test technical knowledge depth — either a different project from Round 2, "
            "or a conceptual/theoretical technical question in the candidate's domain."
        ),
        "fixed": False,
    },
    {
        "index": 3,
        "name": "Behavioral",
        "purpose": "Assess how the candidate handles real challenges: failure, conflict, collaboration, learning.",
        "fixed": False,
    },
]


def _load_prompt(filename: str) -> str:
    path = PROMPTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found: {path}")
    return path.read_text().strip()


# -------------------------------------------------------------------
# STEP 4: Resume → CandidateProfile
# -------------------------------------------------------------------

def analyze_resume(resume_text: str) -> CandidateProfile:
    """
    Send resume text to Ollama and return a validated CandidateProfile.
    Temperature=0.0: faithful, deterministic extraction.
    """
    system_prompt = _load_prompt("resume_analyzer.txt")
    user_prompt = f"Here is the candidate's resume:\n\n{resume_text}"

    raw = generate_json_response(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
    )

    try:
        return CandidateProfile(**raw)
    except ValidationError as e:
        raise ValueError(f"Resume analysis returned invalid data:\n{e}") from e


# -------------------------------------------------------------------
# STEP 5: CandidateProfile → InterviewPlan (coverage guide only)
# -------------------------------------------------------------------

def plan_interview(profile: CandidateProfile) -> InterviewPlan:
    """
    Generate a lightweight interview COVERAGE GUIDE — not questions.

    The plan answers: "Which projects should we cover, and in what order?"
    Actual questions are generated on-the-fly by generate_next_question().

    This single LLM call determines:
      - projects_to_cover: All project names, ordered by priority
      - topics_to_cover: Technical concepts worth testing
      - primary_tech_domain: The candidate's main technical area

    Temperature=0.0: deterministic, reproducible plan.
    """
    project_list = "\n".join(
        f"  [{i+1}] {p.name}: {p.description[:100]} (technologies: {', '.join(p.technologies[:5])})"
        for i, p in enumerate(profile.projects)
    )

    system_prompt = (
        "You are a senior technical interview planner.\n\n"
        "Given a candidate's profile, create an interview coverage guide.\n\n"
        "Your job is NOT to write interview questions.\n"
        "Your job is to decide:\n"
        "  1. Which of the candidate's projects are most worth probing (ALL of them if possible, prioritized)\n"
        "  2. Which technical topics/concepts to test based on their skills\n"
        "  3. What their primary technical domain is\n\n"
        "RULES:\n"
        "- List ALL projects in order of technical significance (most significant first)\n"
        "- Do not invent projects or skills not in the resume\n"
        "- topics_to_cover should be specific concepts, not vague categories\n\n"
        "OUTPUT FORMAT — return only this JSON:\n"
        "{\n"
        '  "projects_to_cover": ["project_name_1", "project_name_2", ...],\n'
        '  "topics_to_cover": ["specific topic 1", "specific topic 2", ...],\n'
        '  "primary_tech_domain": "e.g. Machine Learning, Backend Engineering, Data Engineering"\n'
        "}"
    )

    profile_text = (
        f"Name: {profile.name}\n"
        f"Skills: {', '.join(profile.skills[:20])}\n"
        f"Technical domains: {', '.join(profile.technical_domains)}\n"
        f"Experience: {'; '.join(profile.experience[:3])}\n"
        f"Interview priorities: {', '.join(profile.interview_priorities)}\n\n"
        f"Projects:\n{project_list if project_list else 'None listed'}"
    )

    user_prompt = f"Create the interview coverage guide for this candidate:\n\n{profile_text}"

    try:
        raw = generate_json_response(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
        )
        return InterviewPlan(
            projects_to_cover=raw.get("projects_to_cover", [p.name for p in profile.projects]),
            topics_to_cover=raw.get("topics_to_cover", profile.technical_domains),
            primary_tech_domain=raw.get("primary_tech_domain", profile.technical_domains[0] if profile.technical_domains else "Software Engineering"),
        )
    except Exception:
        # Fallback: use profile data directly
        return InterviewPlan(
            projects_to_cover=[p.name for p in profile.projects],
            topics_to_cover=profile.technical_domains,
            primary_tech_domain=profile.technical_domains[0] if profile.technical_domains else "Software Engineering",
        )


# -------------------------------------------------------------------
# STEP 6/8: Generate next question (truly adaptive, one at a time)
# -------------------------------------------------------------------

def generate_next_question(
    profile: CandidateProfile,
    plan: InterviewPlan,
    question_history: list[str],
    answer_history: list[str],
    evaluation_summary: str,
    current_round_index: int,
    projects_covered: list[str],
    is_follow_up: bool = False,
    follow_up_reason: str = "",
) -> str:
    """
    Generate the NEXT single interview question adaptively.

    This is called for every question in the interview (except the fixed Introduction).
    It uses the FULL conversation history + coverage tracking to decide:
      - What to probe next (based on last answer)
      - Which project to focus on (based on what's still uncovered)
      - How hard to make the question (based on last evaluation)

    Args:
        profile:           Candidate's structured profile
        plan:              Interview coverage guide (projects_to_cover, topics, domain)
        question_history:  All questions asked so far
        answer_history:    All candidate answers so far
        evaluation_summary: Brief summary of the last answer's evaluation
        current_round_index: Which round we're in (0=Intro, 1=Deep Dive, 2=Technical, 3=Behavioral)
        projects_covered:  Project names already discussed in this interview
        is_follow_up:      Whether this should probe the SAME topic deeper
        follow_up_reason:  Why a follow-up is needed (from evaluator)
    """
    system_prompt = _load_prompt("interviewer.txt")

    round_info = INTERVIEW_ROUNDS[current_round_index] if current_round_index < len(INTERVIEW_ROUNDS) else INTERVIEW_ROUNDS[-1]
    round_name = round_info["name"]
    round_purpose = round_info["purpose"]

    # --- Determine project focus for this round ---
    projects_remaining = [p for p in plan.projects_to_cover if p not in projects_covered]

    if current_round_index == 1:
        # Round 2 — focus on the highest-priority uncovered project
        project_focus = plan.projects_to_cover[0] if plan.projects_to_cover else "their most significant project"
        focus_instruction = (
            f"FOCUS PROJECT: '{project_focus}'\n"
            f"Ask a deep, open-ended question about this project — "
            f"architecture, key decisions, challenges, and outcomes.\n"
            f"Do NOT ask a narrow detail question; let the candidate tell the full story."
        )

    elif current_round_index == 2:
        # Round 3 — next uncovered project, or conceptual if no more projects
        if len(plan.projects_to_cover) > 1:
            project_focus = projects_remaining[0] if projects_remaining else plan.projects_to_cover[-1]
            focus_instruction = (
                f"FOCUS PROJECT: '{project_focus}'\n"
                f"Ask about this project — it has NOT been discussed yet in this interview.\n"
                f"Already covered: {', '.join(projects_covered) if projects_covered else 'none'}.\n"
                f"Explore architecture, implementation decisions, or technical challenges specific to this project."
            )
        else:
            # Only one project — shift to conceptual/technical knowledge
            focus_instruction = (
                f"The candidate has only one main project. Shift to CONCEPTUAL technical knowledge.\n"
                f"Their primary domain: {plan.primary_tech_domain}\n"
                f"Topics to explore: {', '.join(plan.topics_to_cover[:3])}\n"
                f"Ask about an underlying concept, tradeoff, or system design challenge — "
                f"not another retelling of the same project."
            )

    elif current_round_index == 3:
        # Round 4 — Behavioral
        focus_instruction = (
            f"BEHAVIORAL ROUND — Ask about a real past experience.\n"
            f"Good topics: project failure, team conflict, tight deadline, "
            f"learning something new quickly, or a difficult technical decision.\n"
            f"If possible, connect it to something visible in their resume.\n"
            f"Do NOT ask a technical knowledge question."
        )
    else:
        focus_instruction = f"Continue the {round_name} round appropriately."

    # --- Build conversation history ---
    history_text = ""
    for i, (q, a) in enumerate(zip(question_history, answer_history), 1):
        history_text += f"\nQ{i}: {q}\nA{i}: {a}\n"

    # --- Profile summary ---
    all_projects = ", ".join(f"'{p.name}'" for p in profile.projects)
    profile_summary = (
        f"Candidate: {profile.name}\n"
        f"All projects on resume: {all_projects}\n"
        f"Projects covered so far in this interview: {', '.join(projects_covered) if projects_covered else 'none yet'}\n"
        f"Projects still to cover: {', '.join(projects_remaining) if projects_remaining else 'all covered'}\n"
        f"Skills: {', '.join(profile.skills[:10])}\n"
        f"Primary domain: {plan.primary_tech_domain}"
    )

    # --- Follow-up vs new question instruction ---
    if is_follow_up:
        question_instruction = (
            f"FOLLOW-UP MODE: The previous answer needs deeper probing.\n"
            f"Reason: {follow_up_reason}\n"
            f"Generate a targeted follow-up question on the same topic.\n"
            f"Do NOT move to a new project or topic yet."
        )
    else:
        question_instruction = (
            f"Generate the next question for the '{round_name}' round.\n"
            f"{focus_instruction}"
        )

    user_prompt = (
        f"CANDIDATE PROFILE:\n{profile_summary}\n\n"
        f"CURRENT ROUND: {round_name}\n"
        f"ROUND PURPOSE: {round_purpose}\n\n"
        f"INTERVIEW HISTORY SO FAR:{history_text if history_text else ' None yet.'}\n\n"
        f"LAST EVALUATION SUMMARY: {evaluation_summary or 'N/A — this is the first question in this round.'}\n\n"
        f"INSTRUCTION:\n{question_instruction}\n\n"
        f"Generate exactly ONE question now. Output only the question text, nothing else."
    )

    return generate_response(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.5,
    )
