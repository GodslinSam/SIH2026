Elenchus AI

Elenchus AI is a hallucination-resistant, multimodal Socratic Physics tutor built with Streamlit, LangGraph, LangChain, Chroma, Groq, and Sentence Transformers.

Features

NCERT-grounded RAG

Socratic tutoring

Prerequisite support

Adaptive cognitive-load fallback

Feynman and counterfactual checkpoints

Bayesian-style mastery tracking

Independent assessment

Handwritten-work OCR

Mathematical answer verification

Assessment focus-integrity monitoring

Project Structure

elenchus/
├── app.py
├── assessment_engine.py
├── bkt_engine.py
├── cognitive_load.py
├── evaluator.py
├── focus_integrity.py
├── math_verifier.py
├── ocr_processor.py
├── prerequisite_graph.py
├── rag_engine.py
├── state_router.py
├── student_interface.py
├── teaching_engine.py
├── vector_ingest.py
├── requirements.txt
├── .env
└── ncert_physics_chapter.pdf

Setup

python -m venv venv
.env\Scripts\Activate.ps1
pip install -r requirements.txt

Configure your API keys and Chroma settings in .env.

Index Curriculum

Place the curriculum PDF as:

ncert_physics_chapter.pdf

Then run:

python vector_ingest.py

Run

python -m streamlit run app.py

Open http://localhost:8501 in your browser.

Learning Flow

Teach → Socratic → Prerequisite Support
→ Adaptive Fallback → Feynman
→ Counterfactual → Independent Assessment

RAG

PDF → Chunks → Embeddings → Chroma
→ Retrieval → Verified Context → Tutor

The tutor is designed to use verified curriculum context and avoid unsupported Physics claims.

Adding More PDFs

Update vector_ingest.py to include additional PDFs, then re-run:

python vector_ingest.py

Security

Never commit .env or API keys.

Rotate exposed credentials.

Focus detection is an application-level integrity feature, not tamper-proof exam security.

License

Add the project's chosen license before publishing.
