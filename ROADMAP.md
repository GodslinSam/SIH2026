# Elenchus AI improvement roadmap

Preserve Python, Streamlit, LangGraph, Groq, Chroma, Sentence Transformers,
NetworkX, Pydantic, SymPy and the existing curriculum and learning design.
Work on an isolated branch; each change should have its own focused commit.

| Order | Improvement | Acceptance criteria |
| --- | --- | --- |
| 01 | Roadmap | Document scope and validation gates. |
| 02 | Mathematical grading | Reject unsafe syntax and incompatible units; accept reasonable rounding. |
| 03 | Learning transitions | Mastery is updated before routing; checkpoint questions are saved before grading. |
| 04 | Mastery tracking | Require multiple independent correct attempts; keep concept state separate. |
| 05 | Cognitive load | Track normal tutoring attempts/errors/hints and time per question. |
| 06 | Evaluator | Supply the preceding question; constrain model output and distinguish service failure. |
| 07 | Prerequisites | Use the existing graph to validate known prerequisite relationships; retrieve prerequisite context. |
| 08 | RAG | Filter weak matches, preserve source metadata and make repeated ingestion safer. |
| 09 | Assessment/OCR | Validate questions, confidence and transcribed answers; avoid grading service errors. |
| 10 | Session integrity | Bound conversation history, persist question-level feedback and avoid presenting focus signals as cheating proof. |
| 11 | Docs/regression | Explain limits and configuration, run offline regression tests, and document live checks. |

## Validation

Run `python -m unittest discover -s tests -v` for offline tests and
`python -m compileall -q .` for syntax checks. Mock external clients when
possible. Perform live Groq/Chroma and Streamlit user-flow checks separately
with authorized credentials before merging. Never commit API keys.
