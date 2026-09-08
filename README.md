# 🤖 Resume-Based AI Technical Interviewer

> **⚠️ Purpose of this project:** This project is a **prompting playground** — its sole purpose is to explore and experiment with different LLM prompting techniques. The interview application is the vehicle; the real learning is in how prompts are designed, structured, and tuned to produce reliable, structured outputs from a local LLM.

---

## What It Does

Upload a PDF or DOCX resume. The app:
1. **Extracts** text from the resume
2. **Analyzes** it using an LLM to build a structured candidate profile
3. **Plans** a personalized 4-round interview based on the profile
4. **Conducts** an adaptive interview — questions are generated one at a time based on your actual answers
5. **Evaluates** each answer in real-time to decide whether to probe deeper or move on
6. **Generates** a final candidate assessment report and a self-critique of the interview quality

Everything runs **100% locally** via [Ollama](https://ollama.com). Your resume never leaves your machine.

---

## Architecture

```
resume-interviewer/
│
├── app.py                  # Streamlit UI — orchestrates the full interview flow
│
├── llm/                    # All LLM-facing logic
│   ├── ollama_client.py    # Low-level Ollama API client (text + JSON modes)
│   ├── interviewer.py      # Resume analysis, interview planning, question generation
│   ├── evaluator.py        # Per-answer evaluation
│   └── judge.py            # Final report + self-evaluation of interview quality
│
├── prompts/                # All system prompts — the heart of this project
│   ├── resume_analyzer.txt   # Extraction prompt (zero-shot, strict JSON)
│   ├── interviewer.txt       # Question generation prompt (few-shot, role-play)
│   ├── evaluator.txt         # Answer scoring prompt (zero-shot, JSON output)
│   ├── judge.txt             # Final assessment prompt (zero-shot, JSON output)
│   └── self_judge.txt        # Self-critique prompt (meta-evaluation)
│
├── models/
│   └── schemas.py          # Pydantic models — validates every LLM response
│
├── utils/
│   └── resume_parser.py    # PDF/DOCX → plain text (deterministic, no LLM)
│
└── requirements.txt
```

### Data Flow

```
PDF/DOCX Upload
      │
      ▼
resume_parser.py        →  plain text
      │
      ▼
interviewer.py          →  analyze_resume()       →  CandidateProfile (JSON)
      │
      ▼
interviewer.py          →  plan_interview()        →  InterviewPlan (coverage guide)
      │
      ▼
 ┌────────────────────────────────────────────────┐
 │              Interview Loop (app.py)            │
 │                                                 │
 │  generate_next_question()  ← adaptive question  │
 │         │                                       │
 │         ▼                                       │
 │  [Candidate answers]                            │
 │         │                                       │
 │         ▼                                       │
 │  evaluate_answer()  →  AnswerEvaluation         │
 │         │                                       │
 │         ▼                                       │
 │  Should follow up?  →  Yes → deeper question    │
 │         │              No  → next round         │
 └────────────────────────────────────────────────┘
      │
      ▼
judge_interview()         →  FinalReport
      │
      ▼
self_evaluate_interview() →  InterviewQualityReport
```

### Key Design Decisions

| Decision | Rationale |
|---|---|
| Questions generated one-at-a-time | True adaptivity — each question responds to the last answer, not a pre-written script |
| Python controls interview flow | Adaptive logic (follow-up vs. advance) lives in Python, not the LLM — the LLM only generates text |
| Separate system & user prompts | Stable behavior instructions in system prompt; dynamic context in user prompt |
| Pydantic validation on all LLM output | The app fails loudly if the model returns garbage, instead of silently using bad data |
| Temperature is explicit per call | Each call chooses its own temperature based on whether it needs creativity or consistency |

---

## Prompt Engineering Showcase

> This is the core learning objective of the project. Every LLM call uses a deliberate prompting technique.

### 1. `prompts/resume_analyzer.txt` — Zero-Shot Extraction Prompt

**Used in:** `llm/interviewer.py` → `analyze_resume()`  
**Temperature:** `0.0` (deterministic)  
**Technique:** **Zero-Shot Structured Extraction**

The LLM is given strict rules and an exact JSON schema, then asked to extract information from an unstructured resume without any examples.

Key techniques used:
- **Role assignment** — `"You are a precise technical resume analyst"`
- **Strict negative constraints** — `"Never invent, fabricate, or infer skills not directly mentioned"` — telling the model what NOT to do is as important as telling it what to do
- **Exact output schema** — the full JSON structure is specified in the prompt so the model knows exactly what shape to return
- **Honest uncertainty instruction** — `"If a field has no information, return an empty list or 'Unknown'"` — teaches the model to express absence rather than hallucinate

```
You are a precise technical resume analyst.
Your job is to extract structured information from a candidate's resume and return it as JSON.

STRICT RULES:
- Only extract information that is explicitly stated in the resume text.
- Never invent, fabricate, or infer skills that are not directly mentioned.
...
```

---

### 2. `prompts/interviewer.txt` — Few-Shot Role-Play Prompt

**Used in:** `llm/interviewer.py` → `generate_next_question()`  
**Temperature:** `0.5` (slight creativity for natural phrasing variation)  
**Technique:** **Few-Shot + Persona + Chain-of-Thought Instruction**

This is the richest prompt in the project. It combines multiple techniques:

- **Persona prompting** — `"You are a senior technical interviewer"` — anchors tone, vocabulary, and behavior
- **Behavioral rules list** — explicit DO and DON'T rules constrain the model's output style
- **Progressive difficulty instruction** — `"Start broad, then probe with increasingly specific questions: Architecture → Decisions → Tradeoffs → Edge cases"` — this is implicit chain-of-thought, guiding the model's reasoning strategy
- **Few-shot examples** — three concrete Q→A→Follow-up examples show the model what good interviewer behavior looks like in practice
- **Output constraint** — `"Return ONLY the next interview question as plain text. No preamble, no explanation, no numbering."` — prevents the model from adding unwanted commentary

The user prompt (built in code) also injects:
- Full conversation history
- Round name and purpose
- Whether this is a follow-up or new question
- Last answer's evaluation summary

```
FEW-SHOT EXAMPLES OF GOOD INTERVIEWER BEHAVIOR:

Example 1:
  Resume claim: "Built a RAG-based document QA system using FAISS and LangChain"
  Good opening question: "Walk me through the architecture of your RAG system."
  After candidate explains: "Why did you choose FAISS over other vector stores?"
  After candidate answers: "What happens when the retrieval step returns irrelevant documents?"
```

---

### 3. `prompts/evaluator.txt` — Zero-Shot JSON Scoring Prompt

**Used in:** `llm/evaluator.py` → `evaluate_answer()`  
**Temperature:** `0.0` (must be consistent and repeatable)  
**Technique:** **Zero-Shot Structured Scoring with Rubric**

This prompt turns the LLM into a consistent scoring engine. Key techniques:

- **Multi-dimensional criteria** — defines separate axes (correctness, depth, clarity, missing concepts) so the model evaluates distinct aspects rather than giving a single vague score
- **Anti-flattery rule** — `"Do not reward fluency over accuracy"` — counters the LLM's natural tendency to reward well-spoken but wrong answers
- **Edge case handling** — `"If the candidate says 'I don't know', score correctness as 0 but note it is honest"` — explicit instruction for a common real-world case
- **Boolean + float outputs** — `is_correct` (bool), `should_follow_up` (bool), `confidence` (float 0–1) — forces the model to commit to discrete decisions that drive application logic

```
You are a technical interview evaluator.

STRICT RULES:
- Do not reward fluency over accuracy.
- Do not penalize brevity if the answer is technically correct.
- If the candidate says "I don't know", score correctness as 0 but note it is honest.
```

---

### 4. `prompts/judge.txt` — Zero-Shot Holistic Assessment Prompt

**Used in:** `llm/judge.py` → `judge_interview()`  
**Temperature:** `0.0` (hiring decisions must be deterministic)  
**Technique:** **Zero-Shot Multi-Criteria Holistic Judgment**

This prompt receives the complete interview transcript + all per-question evaluations and synthesizes a final hiring recommendation. Techniques:

- **Anti-recency bias rule** — `"A single excellent answer should not override multiple weak answers."` — explicitly counters a well-known LLM bias
- **Anchored scoring scale** — detailed descriptions for each score range (0–3, 4–5, 6–7, 8–9, 10) remove ambiguity about what each number means
- **Closed vocabulary output** — `"Recommendation must be one of: 'Strong Hire', 'Hire', 'Borderline', 'No Hire'"` — the model cannot invent new categories

```
SCORING GUIDE (0-10):
  0-3: Significant gaps — does not demonstrate basic understanding
  4-5: Below expectations — understands surface level but lacks depth
  6-7: Meets expectations — solid but not exceptional
  8-9: Exceeds expectations — strong depth and clarity
  10:  Exceptional — rare, reserve for truly outstanding performance
```

---

### 5. `prompts/self_judge.txt` — Meta-Evaluation / Self-Critique Prompt

**Used in:** `llm/judge.py` → `self_evaluate_interview()`  
**Temperature:** `0.0`  
**Technique:** **Self-Evaluation / Reflexion Prompting**

This is the most unusual prompt in the project. After the interview ends, we ask the *same LLM* to critique the quality of the interview it just conducted. This is the **Reflexion** prompting pattern — using the model to evaluate its own outputs.

The model is asked to check:
- Did the interviewer stay grounded in the resume?
- Did difficulty adapt based on answers?
- Were any questions repeated?
- Were any resume claims fabricated (hallucinated)?

This surface is interesting because the model is simultaneously the agent being evaluated and the evaluator. It is given access to the full transcript and profile and must audit its own prior behavior.

```
You are an interview quality auditor.
Your job is to evaluate the quality of the interview itself —
not the candidate's performance, but the interviewer's conduct.

EVALUATE:
- Did the interview stay grounded in the candidate's actual resume?
- Were the questions relevant to the candidate's background?
- Did difficulty progress appropriately?
- Were any questions repeated?
- Did the interviewer fabricate resume claims?
```

---

### Inline Prompt (not a `.txt` file)

**Used in:** `llm/interviewer.py` → `plan_interview()` (system prompt built inline)  
**Temperature:** `0.0`  
**Technique:** **Zero-Shot Coverage Planning**

The interview planner prompt is written directly in Python (not in the `prompts/` folder). This is intentional — it is a narrow, internal-only planning step, not a user-facing behavior. The prompt asks the model to decide *which projects to cover and in what order*, not to write questions.

```python
system_prompt = (
    "You are a senior technical interview planner.\n\n"
    "Your job is NOT to write interview questions.\n"
    "Your job is to decide:\n"
    "  1. Which of the candidate's projects are most worth probing\n"
    "  2. Which technical topics/concepts to test based on their skills\n"
    "  3. What their primary technical domain is\n\n"
    ...
)
```

---

## Prompt Technique Summary Table

| Prompt File | Where Used | Technique | Temperature |
|---|---|---|---|
| `resume_analyzer.txt` | `analyze_resume()` | Zero-Shot Extraction + Strict Constraints | `0.0` |
| `interviewer.txt` | `generate_next_question()` | Few-Shot + Persona + Progressive Strategy | `0.5` |
| `evaluator.txt` | `evaluate_answer()` | Zero-Shot Multi-Criteria Scoring + Rubric | `0.0` |
| `judge.txt` | `judge_interview()` | Zero-Shot Holistic Judgment + Closed Vocabulary | `0.0` |
| `self_judge.txt` | `self_evaluate_interview()` | Self-Evaluation / Reflexion | `0.0` |
| Inline in `plan_interview()` | `plan_interview()` | Zero-Shot Coverage Planning | `0.0` |

---

## Setup

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com) installed and running
- A pulled model (default: `mistral:latest`)

```bash
# Install and start Ollama
ollama serve

# Pull the default model
ollama pull mistral:latest
```

### Install & Run

```bash
# Clone the repo
git clone <your-repo-url>
cd resume-interviewer

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

### Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `mistral:latest` | The model to use |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |

```bash
# Use a different model
OLLAMA_MODEL=llama3.1:8b streamlit run app.py

# Use a remote Ollama instance
OLLAMA_HOST=http://192.168.1.10:11434 streamlit run app.py
```

---

## What to Experiment With

Since this project is a prompting playground, here are the things most worth tweaking:

- **`prompts/resume_analyzer.txt`** — Try removing the strict extraction rules and see how the model starts hallucinating skills
- **`prompts/interviewer.txt`** — Remove the few-shot examples and observe how question quality changes
- **`prompts/evaluator.txt`** — Change `temperature` from `0.0` to `0.5` and run the same Q+A multiple times — you'll see score drift
- **`interviewer.py`** — The `temperature=0.5` on `generate_next_question()` can be raised/lowered to observe creativity vs. consistency tradeoffs
- **`app.py`** — Change `MAX_FOLLOW_UPS_PER_QUESTION` to control adaptive depth

---

## Dependencies

| Package | Purpose |
|---|---|
| `streamlit` | UI framework |
| `ollama` | Python client for local Ollama API |
| `pydantic` | LLM output validation |
| `PyPDF2` | PDF text extraction |
| `python-docx` | DOCX text extraction |

---

## License

MIT — do whatever you want with it, just don't use it to fake interview scores.
