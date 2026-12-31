# Elenchus AI

A Socratic NCERT Physics tutor built for SIH 2026.

## About

Elenchus AI helps students work through Physics concepts by explaining their reasoning and answering guiding questions. It retrieves passages from an indexed NCERT chapter, asks guiding questions, and uses the student's answers to decide when to revisit a concept or move on. The name comes from the Socratic *elenchus*, a method of probing understanding through questions.

## What the tutor does

- Retrieves NCERT passages from persistent ChromaDB and displays their filenames and page numbers when available.
- Uses LangGraph to route each turn to an explanation, a Socratic question, prerequisite help, a simpler prompt, or a checkpoint. Python rules choose the next route using session state and strictly validated model-generated evaluations. Tutoring and checkpoint grading receive the preceding tutor prompt and its supporting NCERT passages. Uncertain, malformed or failed evaluations leave mastery and assessment progress unchanged.
- Updates a Bayesian Knowledge Tracing (BKT) mastery estimate from evaluated Socratic attempts, checkpoint answers, and assessment answers. The session tracks a nonclinical learning-struggle heuristic based on the time since the last tutor prompt, incorrect attempts and explicit hint requests. Three consecutive errors or three hint requests can trigger a simpler lesson even if responses are fast; a correct response or successful support resets the struggle streak.
- Requires **80% estimated mastery and three distinct correctly answered Socratic prompts** before the Feynman checkpoint. Unlocks independent assessment after both checkpoints pass and that mastery requirement is met. The Feynman checkpoint asks the student to explain in their own words. The counterfactual checkpoint asks what would change under different assumptions.
- Accepts typed answers or photos of handwritten work during the assessment. Groq vision proposes a transcription that the learner reviews and can edit before submitting. SymPy checks numerical answers, and a Groq text model evaluates conceptual answers against the stored assessment evidence.

## Run locally

You’ll need Python, a Groq API key (no Chroma API key is needed). The first ingestion may download the `all-MiniLM-L6-v2` embedding model.

1. Clone the repository and install the dependencies in a virtual environment.

   ```bash
   git clone https://github.com/GodslinSam/SIH2026.git
   cd SIH2026
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

   On supported CPU-only Linux/Windows systems, install the tested CPU build of PyTorch before installing the requirements to avoid downloading GPU packages: `python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu`.

   In Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

2. Create a `.env` file in the repository root. Replace the credential placeholders with values from your accounts. The text model below is the default in the code. The optional Qwen vision model was tested with Groq; set it to an available image-capable model, or clear that variable to use typed assessments only.

   ```dotenv
   GROQ_API_KEY=your_groq_api_key
   GROQ_TEXT_MODEL=openai/gpt-oss-120b
   GROQ_VISION_MODEL=qwen/qwen3.8-27b

   CHROMA_COLLECTION=ncert_physics
   CHROMA_MIN_SIMILARITY=0.30
   # Optional; defaults to chroma_db/ beside app.py.
   CHROMA_PERSIST_DIRECTORY=
   ```

3. Index the bundled chapter, then start Streamlit. The database is created locally and persists between restarts; keep the database directory on durable storage for a deployment. Do not commit generated database files. Use a fresh collection for the first run of this version to avoid legacy randomly-IDed chunks. Re-ingesting an identical PDF uses deterministic IDs and upserts the same chunks; use a new collection for a revised PDF or splitter settings.

   ```bash
   python vector_ingest.py
   streamlit run app.py
   ```

4. Open the local URL that Streamlit prints. Ask about a concept covered by the indexed chapter, answer the guiding questions, and expand **Verified NCERT sources used** to see the retrieved references.

## How a session works

```mermaid
flowchart TD
    A["NCERT chapter PDF"] --> B["Persistent ChromaDB index"]
    C["Student message"] --> D["Retrieve NCERT passages"]
    B --> D
    D --> E["Evaluate turn and route lesson"]
    E --> F["Lesson, guiding question, or checkpoint"]
    F --> G["Update session state and mastery"]
    G --> H{"Mastery ≥ 80%, 3 distinct correct prompts, and both checkpoints passed?"}
    H -->|Yes| I["Enable independent assessment"]
    H -->|Keep learning| C
```

The tutor returns an explanation of the retrieval failure when no context comes back. The assessment asks for 10 questions, accepts 5–10 distinct schema-valid questions, retries once with conceptual-only questions if the first set is invalid, checks numerical answer-key syntax, and requires a supporting excerpt found in the supplied NCERT context. This validates the format and provenance, not the factual correctness of every generated key. Browser visibility changes are best-effort local reminders, not proof of cheating; they never cancel an assessment or change its score. Question-level review is saved in the current Streamlit session and displayed only after completion.

## Project structure

| Files | Role |
| --- | --- |
| [app.py](app.py), [student_interface.py](student_interface.py) | Streamlit UI, session state, assessment flow, and source display |
| [vector_ingest.py](vector_ingest.py), [rag_engine.py](rag_engine.py) | PDF chunking, embeddings, indexing, and retrieval |
| [state_router.py](state_router.py), [teaching_engine.py](teaching_engine.py), [evaluator.py](evaluator.py) | Lesson routing, grounded prompts, and structured evaluations |
| [bkt_engine.py](bkt_engine.py), [cognitive_load.py](cognitive_load.py), [prerequisite_graph.py](prerequisite_graph.py) | Mastery updates, the struggle heuristic, and a hand-authored prerequisite graph prototype |
| [assessment_engine.py](assessment_engine.py), [ocr_processor.py](ocr_processor.py), [math_verifier.py](math_verifier.py), [focus_integrity.py](focus_integrity.py) | Assessment generation, transcription, grading, and browser focus detection |

## Prototype limits

- Coverage depends on the PDF and the passages retrieved for a question. Retrieval filters for NCERT provenance metadata, deduplicates candidates and reranks with a configurable local cosine threshold (default 0.30), which is a provisional relevance heuristic, not factual verification. Grounding helps reduce unsupported answers, and model outputs still need review.
- BKT parameters and the three-prompt gate are prototype assumptions, not calibrated using student outcomes; repeated prompts are deduplicated by normalized text only. The evaluator’s confidence scores are model-reported, not calibrated; a score below 0.60 causes the evaluator to abstain rather than record a wrong answer. The prerequisite graph is a small hand-authored prototype, including selected mechanics and electrostatics relationships. The router validates suggested prerequisites against graph edges, retrieves separate NCERT evidence and tracks prerequisite practice separately from the main topic. Unknown relationships do not trigger prerequisite teaching.
- Numerical grading uses restricted arithmetic, supported SI units and a relative tolerance of 0.01%; expected zero requires exact zero. Model-generated numerical keys still require review. Focus monitoring is a browser-based reminder that may not work in every browser or survive a reload. Recent chat/model memory is bounded; progress remains session-local, not durable student storage.
- A live session needs Groq and persistent ChromaDB. ChromaDB stores the indexed chapter and searches its embeddings. Tutoring, grading, and OCR send relevant prompts, text, or images to Groq.

## Verification before merging

Use Python 3.12 (the tested Python version). Direct dependencies are pinned to
versions exercised in regression and live integration testing, including the CPU build
of PyTorch, Sentence Transformers and ChromaDB. LangChain Core and its integration packages
are used directly (the unused top-level `langchain` package is not required).
This is not a complete transitive dependency lock or vulnerability audit.

Copy `.env.example` to a local `.env` and provide your own service credentials.
Never commit real keys. Run:

```bash
python -m pip install -r requirements.txt
python -W error::SyntaxWarning -m compileall -q -f .
python -m unittest discover -s tests -v
python -m scripts.live_smoke
```

The regression suite uses deterministic service doubles for the Streamlit/LangGraph
learning and assessment workflow, a real local Chroma collection with deterministic
test embeddings, and unit tests for BKT, mathematics, retrieval, evaluation,
assessment and OCR. The live smoke test reads the configured persistent ChromaDB collection,
calls Groq, and checks the configured vision model with a synthetic image if available.
It does not ingest or modify indexed documents. The live smoke test exercises actual Sentence
Transformers embeddings, persistent retrieval, Groq tutoring/evaluation, validated assessment
generation and synthetic-image OCR when enabled. A representative real handwriting sample,
manual browser/device acceptance testing and deployment verification are additional checks.

Use a dedicated test collection for re-ingestion of the bundled PDF before live checks.
Do not overwrite production collections. If OCR is intentionally disabled, typed
assessment is available; confirm that scope before release.
