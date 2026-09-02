Elenchus AI

A hallucination-resistant, Socratic NCERT Physics tutor.

Elenchus AI doesn't let a language model freewheel a lesson. It grounds every explanation in retrieved NCERT textbook content, controls the teaching sequence with a deterministic state machine, tracks student mastery with a Bayesian model, and gates the final assessment on demonstrated understanding — not time spent or questions answered.

Named after the Socratic elenchus: the method of teaching through cross-examining questions rather than handing over answers.

Why this exists

Most AI tutoring demos are a system prompt wrapped around a chat model: "act like a patient physics teacher." That's fast to build and easy to break — the model can invent formulas, skip straight to the answer, or declare a student "ready" with no real signal behind it.

Elenchus AI takes the harder path: the language model is only ever the content generator. Every decision that matters pedagogically — what's true, when to move on, how well the student actually understands — is handled by a separate, auditable layer that the LLM does not control.

What it does
Answers only from the NCERT textbook. Every response is grounded in retrieved chapter content. If nothing relevant is retrieved, the tutor says so and refuses to answer rather than guessing.
Teaches Socratically. It asks guiding questions instead of solving problems for the student, and never reveals a final answer mid-lesson.
Detects missing prerequisites mid-conversation and branches into a short prerequisite lesson before returning to the main topic.
Tracks mastery probabilistically using Bayesian Knowledge Tracing, not a raw score.
Adapts to struggle. A cognitive-load signal (latency, attempts, error streaks) can slow the lesson down when a student is overwhelmed.
Requires two independent understanding checks — a Feynman explanation and a counterfactual reasoning question — before unlocking the final test.
Grades handwritten work. Students can photograph scratch-pad solutions; a vision model transcribes (never solves) the handwriting, and SymPy verifies the math symbolically.
Proctors the final assessment. Tab-switch / window-blur detection can auto-cancel an in-progress test.
Architecture
NCERT PDF ──(offline, once)──> vector_ingest.py ──> Chroma vector store
                                                          │
Student message ──> retrieve (RAG) ──> analyze (LLM) ──> state router (deterministic)
                                                          │
                              ┌───────────────────────────┼───────────────────────────┐
                              ▼                           ▼                           ▼
                          Teach node                 Socratic node              Checkpoint node
                       (grounded lesson)         (guiding questions)     (Feynman / counterfactual)
                              │                           │                           │
                              └──────────────> Student model update (BKT + cognitive load)
                                                          │
                                          loops to next turn, or unlocks
                                                          ▼
                                              Independent assessment
                                    (grounded questions, OCR + SymPy + LLM grading,
                                             proctored via focus integrity)

The teaching sequence is a LangGraph state machine: TEACH → SOCRATIC → PREREQUISITE_CHECK → ADAPTIVE_FALLBACK → FEYNMAN → COUNTERFACTUAL → ASSESSMENT. Transitions are decided by a plain Python function thresholding on mastery probability, cognitive load, and prerequisite flags — never by the LLM itself.

Modules
File	Role
app.py	Streamlit UI, session state, assessment flow
state_router.py	LangGraph state machine controlling the lesson sequence
teaching_engine.py	Grounded prompts for teach / Socratic / prerequisite / fallback / checkpoint phases
rag_engine.py	Retrieves NCERT context from the vector store
vector_ingest.py	One-time offline ingestion of the NCERT PDF into the vector store
evaluator.py	LLM-graded evaluation of turns, Feynman/counterfactual checkpoints, assessment answers
assessment_engine.py	Generates the grounded independent assessment
bkt_engine.py	Bayesian Knowledge Tracing mastery model
cognitive_load.py	Deterministic struggle signal from latency/attempts/errors/hints
prerequisite_graph.py	Concept dependency graph (NetworkX)
ocr_processor.py	Vision-model transcription of handwritten scratch work
math_verifier.py	SymPy-based symbolic/numeric answer verification
focus_integrity.py	Browser focus/visibility monitoring during the proctored assessment
student_interface.py	Renders cited NCERT sources used in a response
Tech stack
Streamlit — UI and session state
LangGraph — pedagogical state machine
LangChain + Groq — LLM orchestration and fast inference
ChromaDB + sentence-transformers (all-MiniLM-L6-v2) — vector retrieval
SymPy — symbolic and numeric math verification
NetworkX — prerequisite concept graph
Pydantic — validated, structured LLM outputs
Setup
1. Install dependencies
bash
pip install -r requirements.txt
2. Configure environment

Create a .env file:

env
GROQ_API_KEY=your_groq_key
GROQ_TEXT_MODEL=openai/gpt-oss-120b
GROQ_VISION_MODEL=qwen/qwen3.6-27b

CHROMA_COLLECTION=ncert_physics
CHROMA_TENANT=your_chroma_tenant
CHROMA_DATABASE=your_chroma_database
CHROMA_API_KEY=your_chroma_cloud_key
3. Ingest the textbook (run once)
bash
python vector_ingest.py

This chunks ncert_physics_chapter.pdf and embeds it into the Chroma collection. Re-run this any time the source PDF changes.

4. Run the app
bash
streamlit run app.py
How a session flows
A student's first message sets the session topic.
Every turn retrieves NCERT context, then a state router decides whether to teach, ask a Socratic question, address a missing prerequisite, slow down, or move to a checkpoint — based on mastery probability and cognitive load, not LLM discretion.
Passing a Feynman explanation check and a counterfactual reasoning check, plus reaching sufficient mastery, unlocks the independent assessment.
The assessment is generated fresh from the same verified context, graded via symbolic math verification and grounded LLM evaluation, with typed or handwritten (OCR'd) answers and focus-integrity proctoring throughout.
Known limitations

Being upfront about these — they're understood, scoped, and mostly small fixes rather than open questions:

Mastery updates only at checkpoints. Mastery currently updates after Feynman/counterfactual checkpoints and assessment answers, not during ordinary Socratic dialogue — closing this loop is a small, identified fix.
Confidence scores are self-reported by the LLM, not calibrated via log-probabilities or self-consistency sampling. They're used as a threshold gate, which is a known-imperfect signal.
The prerequisite graph is a small hand-authored example (a handful of edges), not yet auto-derived from the textbook, and isn't currently cross-checked against the LLM's own prerequisite claims.
Numeric answer verification uses a tight exact-equality tolerance, which can reject correctly-rounded answers.
Single external dependency (Chroma Cloud) for retrieval — a local/offline vector store swap removes this as a live-demo risk.
