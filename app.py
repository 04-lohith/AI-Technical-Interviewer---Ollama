"""
app.py — Resume-Based AI Technical Interviewer

Main Streamlit application.

Flow:
  Upload Resume → Analyze → Plan → Interview Loop → Final Report → Quality Report

Session State keys:
  stage:                  "upload" | "analyzing" | "ready" | "interviewing" | "complete"
  resume_text:            extracted plain text
  profile:                CandidateProfile
  plan:                   InterviewPlan
  current_question:       str
  question_history:       list[str]
  answer_history:         list[str]
  evaluation_history:     list[AnswerEvaluation]
  follow_up_count:        int (follow-ups on current planned question)
  planned_q_index:        int (which planned question we're on)
  final_report:           FinalReport
  quality_report:         InterviewQualityReport
  error:                  str | None
"""

import sys
import os

# Make sure project root is on path when running from inside the folder
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st

from llm.ollama_client import check_ollama_health
from llm.interviewer import analyze_resume, plan_interview, generate_next_question
from llm.evaluator import evaluate_answer, summarize_evaluation
from llm.judge import judge_interview, self_evaluate_interview
from utils.resume_parser import parse_resume

# -------------------------------------------------------------------
# Page config
# -------------------------------------------------------------------
st.set_page_config(
    page_title="AI Technical Interviewer",
    page_icon="🤖",
    layout="centered",
)

MAX_PLANNED_QUESTIONS = 4
MAX_FOLLOW_UPS_PER_QUESTION = 1  # Allow 1 follow-up per planned question


# -------------------------------------------------------------------
# Session state initialization
# -------------------------------------------------------------------
def init_state():
    defaults = {
        "stage": "upload",
        "resume_text": "",
        "profile": None,
        "plan": None,
        "current_question": None,
        "question_history": [],
        "answer_history": [],
        "evaluation_history": [],
        "follow_up_count": 0,
        "planned_q_index": 0,
        "final_report": None,
        "quality_report": None,
        "error": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_state()


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
def reset_interview():
    """Reset all session state back to upload stage."""
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    init_state()


def questions_asked() -> int:
    return len(st.session_state.question_history)


def total_planned() -> int:
    return len(st.session_state.plan.questions) if st.session_state.plan else MAX_PLANNED_QUESTIONS


def interview_complete() -> bool:
    """
    Interview ends when we've covered all planned questions
    (including their follow-ups).
    """
    return st.session_state.planned_q_index >= total_planned()


# -------------------------------------------------------------------
# UI Header
# -------------------------------------------------------------------
st.title("🤖 AI Technical Interviewer")
st.caption("Powered by Ollama · Runs 100% locally · Your resume never leaves your machine")

# Ollama health banner
healthy, model_or_err = check_ollama_health()
if not healthy:
    st.error(f"⚠️ Ollama issue: {model_or_err}")
    st.stop()
else:
    st.success(f"✅ Ollama ready · Model: `{model_or_err}`")

st.divider()

# -------------------------------------------------------------------
# STAGE: Upload & Analyze
# -------------------------------------------------------------------
if st.session_state.stage == "upload":
    st.subheader("📄 Step 1 — Upload Your Resume")
    st.write("Upload a PDF or DOCX resume. The AI will analyze it and conduct a personalized technical interview.")

    uploaded_file = st.file_uploader(
        "Choose your resume file",
        type=["pdf", "docx"],
        help="PDF recommended. DOCX also supported.",
    )

    if uploaded_file:
        st.info(f"File: `{uploaded_file.name}` ({uploaded_file.size:,} bytes)")

        if st.button("🔍 Analyze Resume", type="primary", use_container_width=True):
            with st.spinner("Extracting text from resume..."):
                try:
                    file_bytes = uploaded_file.read()
                    resume_text = parse_resume(file_bytes, uploaded_file.name)
                    st.session_state.resume_text = resume_text
                except ValueError as e:
                    st.error(f"Resume extraction failed: {e}")
                    st.stop()

            with st.spinner("Analyzing resume with AI... (this may take 30–60 seconds)"):
                try:
                    profile = analyze_resume(st.session_state.resume_text)
                    st.session_state.profile = profile
                except (ValueError, RuntimeError, ConnectionError) as e:
                    st.error(f"Resume analysis failed: {e}")
                    st.stop()

            with st.spinner("Generating personalized interview plan..."):
                try:
                    plan = plan_interview(st.session_state.profile)
                    st.session_state.plan = plan
                except (ValueError, RuntimeError) as e:
                    st.error(f"Interview planning failed: {e}")
                    st.stop()

            st.session_state.stage = "ready"
            st.rerun()


# -------------------------------------------------------------------
# STAGE: Show Profile & Plan, then start interview
# -------------------------------------------------------------------
elif st.session_state.stage == "ready":
    profile = st.session_state.profile
    plan = st.session_state.plan

    st.subheader("✅ Resume Analyzed Successfully")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Name:** {profile.name}")
        st.markdown(f"**Technical Domains:** {', '.join(profile.technical_domains)}")
        if profile.education:
            st.markdown(f"**Education:** {profile.education[0]}")

    with col2:
        if profile.skills:
            st.markdown("**Key Skills:**")
            st.write(", ".join(profile.skills[:12]))

    if profile.projects:
        st.markdown("**Projects Identified:**")
        for p in profile.projects:
            st.markdown(f"- **{p.name}** — {', '.join(p.technologies[:5])}")

    st.divider()

    st.info(
        f"📋 A personalized **{len(plan.questions)}-round interview** has been prepared based on your resume. "
        "It will cover: Introduction → Resume Deep Dive → Technical Deep Dive → Behavioral."
    )

    st.divider()

    if st.button("🎙️ Start Interview", type="primary", use_container_width=True):
        # First question is always fixed: "Tell me about yourself"
        st.session_state.current_question = "To get started, could you please introduce yourself and give me a brief overview of your background and what you're currently working on?"
        st.session_state.stage = "interviewing"
        st.rerun()


# -------------------------------------------------------------------
# STAGE: Active Interview
# -------------------------------------------------------------------
elif st.session_state.stage == "interviewing":
    profile = st.session_state.profile
    plan = st.session_state.plan

    total_q = total_planned()
    asked = questions_asked()

    # Determine current round label from the plan
    ROUND_LABELS = [
        "Round 1 · Introduction",
        "Round 2 · Resume Deep Dive",
        "Round 3 · Technical Deep Dive",
        "Round 4 · Behavioral",
    ]
    current_idx = min(st.session_state.planned_q_index, total_q - 1)
    round_label = ROUND_LABELS[current_idx] if current_idx < len(ROUND_LABELS) else f"Round {current_idx + 1}"

    # Progress
    display_num = min(st.session_state.planned_q_index + 1, total_q)
    st.progress(display_num / total_q, text=f"{round_label}  ·  {display_num} of {total_q} rounds")

    st.subheader(round_label)
    st.info(st.session_state.current_question)

    # Answer input
    answer = st.text_area(
        "Your Answer",
        placeholder="Type your answer here. Take your time — think through it.",
        height=180,
        key=f"answer_{asked}",
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        submit = st.button("📤 Submit Answer", type="primary", use_container_width=True)
    with col2:
        skip = st.button("⏭️ Skip", use_container_width=True)

    if submit or skip:
        candidate_answer = answer.strip() if (submit and answer.strip()) else "I don't know."

        # Record Q+A
        st.session_state.question_history.append(st.session_state.current_question)
        st.session_state.answer_history.append(candidate_answer)

        with st.spinner("Evaluating your answer..."):
            try:
                evaluation = evaluate_answer(
                    question=st.session_state.current_question,
                    answer=candidate_answer,
                    profile=profile,
                )
                st.session_state.evaluation_history.append(evaluation)
                eval_summary = summarize_evaluation(evaluation)
            except Exception as e:
                st.warning(f"Evaluation had an issue: {e}. Continuing interview.")
                evaluation = None
                eval_summary = "Evaluation unavailable."

        # Adaptive decision logic (Python controls the flow, not the LLM)
        follow_up_count = st.session_state.follow_up_count
        should_follow_up = (
            evaluation is not None
            and evaluation.should_follow_up
            and follow_up_count < MAX_FOLLOW_UPS_PER_QUESTION
            and not skip
        )

        if interview_complete():
            # We've finished all planned questions
            st.session_state.stage = "complete"
            st.rerun()
        else:
            if should_follow_up:
                st.session_state.follow_up_count += 1
            else:
                # Move to next planned question
                st.session_state.planned_q_index += 1
                st.session_state.follow_up_count = 0

            if interview_complete():
                st.session_state.stage = "complete"
                st.rerun()
            else:
                next_round_index = st.session_state.planned_q_index

                # Fixed round: only Introduction (index 0) is pre-set.
                # LLM-generated rounds (Deep Dive=1, Technical=2, Behavioral=3) use adaptive generation.
                FIXED_ROUND_INDICES = {0}

                if next_round_index in FIXED_ROUND_INDICES or should_follow_up:
                    # Use the plan directly for fixed rounds, or generate follow-up for current round
                    with st.spinner("Preparing next question..."):
                        try:
                            if not should_follow_up and next_round_index in FIXED_ROUND_INDICES:
                                # Use the pre-planned fixed question verbatim
                                next_q = plan.questions[next_round_index].question
                            else:
                                planned_qs = [q.question for q in plan.questions]
                                next_q = generate_next_question(
                                    profile=profile,
                                    planned_questions=planned_qs,
                                    question_history=st.session_state.question_history,
                                    answer_history=st.session_state.answer_history,
                                    evaluation_summary=eval_summary,
                                    is_follow_up=should_follow_up,
                                    follow_up_reason=evaluation.follow_up_reason if (evaluation and should_follow_up) else "",
                                    current_round_index=st.session_state.planned_q_index if should_follow_up else next_round_index,
                                )
                            st.session_state.current_question = next_q
                        except Exception as e:
                            st.error(f"Failed to generate next question: {e}")
                            st.stop()
                else:
                    with st.spinner("Preparing next question..."):
                        try:
                            planned_qs = [q.question for q in plan.questions]
                            next_q = generate_next_question(
                                profile=profile,
                                planned_questions=planned_qs,
                                question_history=st.session_state.question_history,
                                answer_history=st.session_state.answer_history,
                                evaluation_summary=eval_summary,
                                is_follow_up=False,
                                follow_up_reason="",
                                current_round_index=next_round_index,
                            )
                            st.session_state.current_question = next_q
                        except Exception as e:
                            st.error(f"Failed to generate next question: {e}")
                            st.stop()

                st.rerun()

    # Show conversation history (collapsed)
    if st.session_state.question_history:
        with st.expander("📜 Interview History"):
            for i, (q, a) in enumerate(
                zip(st.session_state.question_history, st.session_state.answer_history), 1
            ):
                st.markdown(f"**Q{i}:** {q}")
                st.markdown(f"**A:** {a}")
                st.divider()


# -------------------------------------------------------------------
# STAGE: Complete — Generate Reports
# -------------------------------------------------------------------
elif st.session_state.stage == "complete":
    profile = st.session_state.profile

    st.subheader("🏁 Interview Complete")
    st.write(f"You answered {questions_asked()} questions. Generating your report...")

    # Generate final report if not already done
    if st.session_state.final_report is None:
        with st.spinner("Generating final assessment... (30–60 seconds)"):
            try:
                report = judge_interview(
                    profile=profile,
                    question_history=st.session_state.question_history,
                    answer_history=st.session_state.answer_history,
                    evaluations=st.session_state.evaluation_history,
                )
                st.session_state.final_report = report
            except Exception as e:
                st.error(f"Final report generation failed: {e}")

    if st.session_state.quality_report is None:
        with st.spinner("Running interview self-evaluation..."):
            try:
                quality = self_evaluate_interview(
                    profile=profile,
                    question_history=st.session_state.question_history,
                    answer_history=st.session_state.answer_history,
                )
                st.session_state.quality_report = quality
            except Exception as e:
                st.warning(f"Interview quality report failed: {e}")

    # --- Display Final Report ---
    if st.session_state.final_report:
        report = st.session_state.final_report
        st.divider()
        st.subheader("📊 Final Assessment")

        rec_color = {
            "Strong Hire": "🟢",
            "Hire": "🔵",
            "Borderline": "🟡",
            "No Hire": "🔴",
        }.get(report.recommendation, "⚪")

        st.markdown(f"## {rec_color} {report.recommendation}")
        st.caption(f"Confidence: {report.confidence:.0%}")

        st.divider()
        col1, col2, col3 = st.columns(3)
        col1.metric("Overall Score", f"{report.overall_score}/10")
        col2.metric("Technical Knowledge", f"{report.technical_knowledge}/10")
        col3.metric("Project Understanding", f"{report.project_understanding}/10")

        col4, col5, col6 = st.columns(3)
        col4.metric("Problem Solving", f"{report.problem_solving}/10")
        col5.metric("Communication", f"{report.communication}/10")
        col6.metric("Technical Depth", f"{report.technical_depth}/10")

        st.divider()

        col_s, col_w = st.columns(2)
        with col_s:
            st.markdown("**✅ Strengths**")
            for s in report.strengths:
                st.markdown(f"- {s}")

        with col_w:
            st.markdown("**⚠️ Areas for Improvement**")
            for w in report.weaknesses:
                st.markdown(f"- {w}")

        if report.recommended_topics:
            st.markdown("**📚 Recommended Study Topics**")
            st.write(", ".join(report.recommended_topics))

    # --- Display Quality Report ---
    if st.session_state.quality_report:
        quality = st.session_state.quality_report
        st.divider()
        st.subheader("🔍 Interview Quality Report")
        st.caption("Self-evaluation of the AI interviewer's conduct")

        col1, col2, col3 = st.columns(3)
        col1.metric("Interview Quality", f"{quality.interview_quality:.1f}/10")
        col2.metric("Resume Grounding", f"{quality.resume_grounding:.1f}/10")
        col3.metric("Question Relevance", f"{quality.question_relevance:.1f}/10")

        col4, col5 = st.columns(2)
        col4.metric("Difficulty Adaptation", f"{quality.difficulty_adaptation:.1f}/10")
        col5.metric("Follow-up Quality", f"{quality.follow_up_quality:.1f}/10")

        if quality.issues:
            st.markdown("**Issues Detected:**")
            for issue in quality.issues:
                st.markdown(f"- {issue}")

        if quality.recommendations:
            st.markdown("**Recommendations for Better Interviews:**")
            for rec in quality.recommendations:
                st.markdown(f"- {rec}")

    # --- Conversation History ---
    st.divider()
    with st.expander("📜 Full Interview Transcript"):
        for i, (q, a) in enumerate(
            zip(st.session_state.question_history, st.session_state.answer_history), 1
        ):
            st.markdown(f"**Q{i}:** {q}")
            st.markdown(f"**Your Answer:** {a}")
            if i <= len(st.session_state.evaluation_history):
                ev = st.session_state.evaluation_history[i - 1]
                with st.expander(f"📋 Evaluation for Q{i}"):
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Correctness", f"{ev.correctness}/10")
                    col2.metric("Depth", f"{ev.technical_depth}/10")
                    col3.metric("Clarity", f"{ev.clarity}/10")
                    if ev.missing_concepts:
                        st.write(f"**Missing:** {', '.join(ev.missing_concepts)}")
            st.divider()

    # --- Reset Button ---
    st.divider()
    if st.button("🔄 Start New Interview", use_container_width=True):
        reset_interview()
        st.rerun()
