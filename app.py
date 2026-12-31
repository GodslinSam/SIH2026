import base64
from copy import deepcopy
import io
import time
import re
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

from assessment_engine import AssessmentEngine
from bkt_engine import BKTEngine
from cognitive_load import calculate_cognitive_load
from evaluator import GroundedEvaluator
from focus_integrity import (
    inject_focus_integrity_detector
)
from math_verifier import (
    verify_numeric_answer
)
from ocr_processor import (
    ScratchpadOCRProcessor
)
from rag_engine import (
    NCERTRetriever
)
from state_router import (
    app as tutor_graph,
    learning_response_generated,
)
from student_interface import (
    show_sources
)


load_dotenv()


# ============================================================
# PAGE
# ============================================================
def render_response(text):

    # Convert LaTeX display delimiters into
    # Streamlit/Markdown-compatible delimiters.

    text = re.sub(
        r'\\\[(.*?)\\\]',
        r'$$\1$$',
        text,
        flags=re.DOTALL
    )

    text = re.sub(
        r'\\\((.*?)\\\)',
        r'$\1$',
        text,
        flags=re.DOTALL
    )

    st.markdown(text)
st.set_page_config(

    page_title="Elenchus AI — Socratic Tutor",

    page_icon="🎓",

    layout="wide"
)


# ============================================================
# INITIAL SESSION STATE
# ============================================================

DEFAULTS = {

    "phase":
        "INITIAL",

    "topic":
        "",

    "messages":
        [],

    "conversation":
        "",

    "last_learning_prompt":
        "",

    "last_learning_context":
        "",

    "mastery_prob":
        0.50,

    "cognitive_load":
        0.00,

    "feynman_passed":
        False,

    "counterfactual_passed":
        False,

    "prerequisite_needed":
        False,

    "prerequisite_concept":
        "",

    "active_prerequisite":
        "",

    "assessment_questions":
        [],

    "assessment_index":
        0,

    "assessment_results":
        [],

    "assessment_active":
        False,

    "test_canceled":
        False,

    "attempts":
        0,

    "consecutive_errors":
        0,

    "repeated_hints":
        0,

    "start_time":
        time.time(),

    "prompt_started_at":
        None,

    "assessment_generated":
        False,

}


for key, value in DEFAULTS.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ============================================================
# OBJECTS
# ============================================================

if "bkt_engine" not in st.session_state:

    st.session_state.bkt_engine = (
        BKTEngine()
    )


if "ocr_processor" not in st.session_state:

    st.session_state.ocr_processor = (
        ScratchpadOCRProcessor()
    )


if "assessment_engine" not in st.session_state:

    st.session_state.assessment_engine = (
        AssessmentEngine()
    )


if "evaluator" not in st.session_state:

    st.session_state.evaluator = (
        GroundedEvaluator()
    )


if "retriever" not in st.session_state:

    st.session_state.retriever = (
        NCERTRetriever()
    )


# ============================================================
# RESET
# ============================================================

def reset_session():

    for key in DEFAULTS:

        st.session_state.pop(
            key,
            None
        )

    st.session_state.bkt_engine = (
        BKTEngine()
    )

    st.session_state.ocr_processor = (
        ScratchpadOCRProcessor()
    )

    st.session_state.assessment_engine = (
        AssessmentEngine()
    )

    st.session_state.evaluator = (
        GroundedEvaluator()
    )

    st.session_state.retriever = (
        NCERTRetriever()
    )

    st.session_state.start_time = (
        time.time()
    )

    st.rerun()


# ============================================================
# COGNITIVE LOAD
# ============================================================

def update_cognitive_load():

    elapsed = (
        time.time()
        -
        st.session_state.start_time
    )

    st.session_state.cognitive_load = (
        calculate_cognitive_load(

            elapsed_seconds=elapsed,

            attempts=(
                st.session_state.attempts
            ),

            consecutive_errors=(
                st.session_state.consecutive_errors
            ),

            repeated_hints=(
                st.session_state.repeated_hints
            ),
        )
    )


# Assessment activity is separate from tutoring adaptation. During tutoring,
# the graph updates the score only when the current message is evaluated.
if st.session_state.assessment_active:
    update_cognitive_load()


# ============================================================
# FOCUS VIOLATION
# ============================================================

if (
    st.query_params.get(
        "focus_violation"
    )
    == "true"
):

    st.session_state.assessment_active = (
        False
    )

    st.session_state.test_canceled = (
        True
    )

    st.query_params.clear()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header(
        "🧠 Student Model"
    )

    mastery_placeholder = st.empty()

    mastery_placeholder.metric(
        "Concept Mastery P(L)",
        f"{st.session_state.mastery_prob * 100:.1f}%"
    )

    mastery_progress_placeholder = st.empty()

    mastery_progress_placeholder.progress(
        float(
            st.session_state.mastery_prob
        )
    )

    load_placeholder = st.empty()
    load_placeholder.metric(
        "Learning Struggle Signal",
        f"{st.session_state.cognitive_load:.2f}",
        help="Heuristic based on response time, incorrect attempts and hint requests; not a clinical measure.",
    )

    st.write(
        "**Current Phase:**"
    )

    st.code(
        st.session_state.phase
    )

    if st.session_state.topic:

        st.write(
            f"**Topic:** "
            f"{st.session_state.topic}"
        )

    st.divider()

    st.caption(
        "RAG grounds the tutor in NCERT. "
        "LangGraph controls the pedagogical state. "
        "The LLM does not decide the overall workflow."
    )

    st.divider()

    if st.button(
        "🔄 Reset Learning Session"
    ):

        reset_session()


# ============================================================
# ASSESSMENT CANCELED
# ============================================================

if st.session_state.test_canceled:

    st.title(
        "🎓 Elenchus AI"
    )

    st.error(
        "❌ INDEPENDENT ASSESSMENT TERMINATED"
    )

    st.warning(
        "The assessment page became hidden. "
        "Your independent assessment attempt "
        "has been canceled."
    )

    if st.button(
        "Start New Learning Session"
    ):

        reset_session()

    st.stop()


# ============================================================
# INDEPENDENT ASSESSMENT
# ============================================================

if st.session_state.assessment_active:

    # Focus detection ONLY here.
    inject_focus_integrity_detector()

    st.title(
        "🔒 Independent Assessment"
    )

    st.warning(
        "Focus Integrity is active. "
        "Do not switch tabs or leave the assessment window. "
        "A detected focus violation cancels the attempt."
    )

    questions = (
        st.session_state.assessment_questions
    )

    index = (
        st.session_state.assessment_index
    )

    # --------------------------------------------------------
    # COMPLETED
    # --------------------------------------------------------

    if index >= len(questions):

        st.session_state.assessment_active = (
            False
        )

        st.session_state.phase = (
            "COMPLETED"
        )

        score = sum(
            st.session_state.assessment_results
        )

        st.success(
            "🎉 Independent assessment completed!"
        )

        st.metric(
            "Score",
            f"{score}/{len(questions)}"
        )

        st.metric(
            "Final Mastery",
            f"{st.session_state.mastery_prob * 100:.1f}%"
        )

        if score == len(questions):

            st.success(
                "Excellent. All assessment questions "
                "were answered correctly."
            )

        elif score >= len(questions) * 0.7:

            st.info(
                "Good performance. Review the questions "
                "that caused difficulty before moving on."
            )

        else:

            st.warning(
                "The assessment shows that the concept "
                "needs more practice."
            )

        st.stop()

    # --------------------------------------------------------
    # CURRENT QUESTION
    # --------------------------------------------------------

    question = questions[index]

    st.progress(
        index / len(questions)
    )

    st.subheader(

        f"Question {index + 1} "
        f"of {len(questions)}"

    )

    st.info(
        question["question"]
    )

    # --------------------------------------------------------
    # ANSWER
    # --------------------------------------------------------

    uploaded = st.file_uploader(

        "Upload handwritten working",

        type=[
            "jpg",
            "jpeg",
            "png"
        ],

        key=f"scratchpad_{index}"

    )

    typed_answer = st.text_area(

        "Or enter your final answer",

        key=f"typed_answer_{index}",

        height=100

    )

    # --------------------------------------------------------
    # SUBMIT
    # --------------------------------------------------------

    if st.button(

        "Submit Answer",

        type="primary"

    ):

        answer = (
            typed_answer
            .strip()
        )

        ocr_result = None

        # ====================================================
        # OCR
        # ====================================================

        if uploaded:

            try:

                image = (
                    Image
                    .open(uploaded)
                    .convert("RGB")
                )

                buffer = (
                    io.BytesIO()
                )

                image.save(
                    buffer,
                    format="JPEG"
                )

                image_b64 = (
                    base64.b64encode(
                        buffer.getvalue()
                    )
                    .decode("utf-8")
                )

                with st.spinner(
                    "Reading handwritten solution..."
                ):

                    ocr_result = (
                        st.session_state
                        .ocr_processor
                        .process_scratchpad_image(
                            image_b64
                        )
                    )

                if (
                    ocr_result["status"]
                    == "success"
                ):

                    ocr_confidence = (
                        ocr_result[
                            "confidence"
                        ]
                    )

                    if ocr_confidence >= 0.60:

                        answer = (
                            ocr_result[
                                "final_expression"
                            ]
                            or answer
                        )

                    else:

                        st.warning(
                            "The handwriting OCR confidence "
                            "is too low to safely use the "
                            "transcription as an answer."
                        )

            except Exception as exc:

                st.error(
                    f"Could not process image: {exc}"
                )

        # ====================================================
        # EMPTY ANSWER
        # ====================================================

        if not answer:

            st.warning(
                "Please enter an answer or upload "
                "a readable handwritten solution."
            )

            st.stop()

        # ====================================================
        # EVALUATION
        # ====================================================

        is_correct = False

        evaluation_feedback = ""

        # ----------------------------------------------------
        # NUMERICAL
        # ----------------------------------------------------

        if question.get(
            "expected_expression"
        ):

            is_correct = (
                verify_numeric_answer(

                    answer,

                    question[
                        "expected_expression"
                    ]
                )
            )

        # ----------------------------------------------------
        # CONCEPTUAL
        # ----------------------------------------------------

        else:

            retrieval = (
                st.session_state
                .retriever
                .retrieve(

                    question[
                        "question"
                    ],

                    k=5

                )
            )

            evaluation = (
                st.session_state
                .evaluator
                .evaluate_assessment_answer(

                    retrieval[
                        "context"
                    ],

                    question[
                        "question"
                    ],

                    answer

                )
            )

            if evaluation.status != "ok":
                st.warning(
                    "This answer could not be reliably evaluated. "
                    "Please retry the same question. Your score and mastery are unchanged."
                )
                st.stop()

            is_correct = evaluation.correct

            evaluation_feedback = (
                evaluation.feedback
            )

        # ====================================================
        # BKT
        # ====================================================

        st.session_state.attempts += 1
        st.session_state.mastery_prob = (

            st.session_state
            .bkt_engine
            .update(

                st.session_state.topic,

                is_correct

            )
        )

        # ====================================================
        # RESULT
        # ====================================================

        if is_correct:

            st.session_state.consecutive_errors = 0

            st.success(
                "✓ Correct."
            )

        else:

            st.session_state.consecutive_errors += 1

            st.warning(
                "✗ Answer recorded as incorrect."
            )

            # IMPORTANT:
            # Don't leak the correct answer during
            # independent assessment.

            st.caption(
                "The solution is intentionally not "
                "revealed during the independent assessment."
            )

        # ----------------------------------------------------
        # Optional evaluator feedback
        # ----------------------------------------------------

        if (
            evaluation_feedback
            and not is_correct
        ):

            st.caption(
                evaluation_feedback
            )

        # ----------------------------------------------------
        # OCR record
        # ----------------------------------------------------

        if ocr_result:

            with st.expander(
                "OCR Verification Record"
            ):

                st.json(
                    ocr_result
                )

        # ----------------------------------------------------
        # Save result
        # ----------------------------------------------------

        st.session_state.assessment_results.append(
            is_correct
        )

        st.session_state.assessment_index += 1
        st.session_state.start_time = time.time()
        st.session_state.attempts = 0

        st.rerun()

    st.stop()


# ============================================================
# NORMAL TUTORING
# ============================================================

st.title(
    "🎓 Elenchus AI"
)

st.caption(
    "Hallucination-Resistant Multimodal "
    "Socratic Physics Tutor"
)

st.markdown(
    """
### Learning Path

**Teach → Socratic → Prerequisite Support → Adaptive Fallback
→ Feynman → Counterfactual → Independent Assessment**
"""
)


# ============================================================
# CONVERSATION
# ============================================================

for message in (
    st.session_state.messages
):

    with st.chat_message(
        message["role"]
    ):
        render_response(
            message["content"]
        )


# ============================================================
# CHAT
# ============================================================

user_query = st.chat_input(

    "Ask about a Physics concept or problem..."

)


if user_query:

    # --------------------------------------------------------
    # First query becomes the topic.
    # --------------------------------------------------------

    if not st.session_state.topic:

        st.session_state.topic = (
            user_query
        )

        st.session_state.phase = (
            "INITIAL"
        )

    # --------------------------------------------------------
    # Save user message
    # --------------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_query
        }
    )

    with st.chat_message(
        "user"
    ):

        st.markdown(
            user_query
        )

    previous_phase = (
        st.session_state.phase
    )

    # --------------------------------------------------------
    # Graph input
    # --------------------------------------------------------

    prompt_started_at = st.session_state.prompt_started_at
    response_elapsed = (
        max(0.0, time.monotonic() - prompt_started_at)
        if prompt_started_at is not None else 0.0
    )
    inputs = {

        "student_query":
            user_query,

        "topic":
            st.session_state.topic,

        "phase":
            previous_phase,

        "ncert_context":
            "",

        "sources":
            [],

        "intent":
            "",

        "prerequisite_needed":
            st.session_state
            .prerequisite_needed,

        "prerequisite_concept":
            st.session_state
            .prerequisite_concept,

        "active_prerequisite":
            st.session_state.active_prerequisite,

        "cognitive_load":
            st.session_state
            .cognitive_load,

        "attempts": st.session_state.attempts,
        "consecutive_errors": st.session_state.consecutive_errors,
        "repeated_hints": st.session_state.repeated_hints,
        "response_elapsed_seconds": response_elapsed,

        "mastery_prob":
            st.session_state
            .mastery_prob,

        "bkt_engine":
            deepcopy(st.session_state.bkt_engine),

        "last_learning_prompt":
            st.session_state.last_learning_prompt,

        "last_learning_context":
            st.session_state.last_learning_context,

        "evaluation_status": "ok",

        "feynman_passed":
            st.session_state
            .feynman_passed,

        "counterfactual_passed":
            st.session_state
            .counterfactual_passed,

        "conversation":
            st.session_state
            .conversation,

        "response":
            "",
    }

    # --------------------------------------------------------
    # Run LangGraph
    # --------------------------------------------------------

    with st.spinner(
        "Retrieving verified NCERT context..."
    ):

        result = (
            tutor_graph.invoke(
                inputs
            )
        )

    bot_response = (
        result.get(
            "response",
            ""
        )
    )

    # The graph has already recorded the observation and chosen the
    # next phase. Streamlit only persists/render its returned state.
    st.session_state.bkt_engine = result["bkt_engine"]
    st.session_state.mastery_prob = result["mastery_prob"]
    st.session_state.last_learning_prompt = result.get("last_learning_prompt", "")
    st.session_state.last_learning_context = result.get("last_learning_context", "")
    st.session_state.feynman_passed = result["feynman_passed"]
    st.session_state.counterfactual_passed = result["counterfactual_passed"]
    for key in ("attempts", "consecutive_errors", "repeated_hints", "cognitive_load"):
        st.session_state[key] = result[key]
    load_placeholder.metric(
        "Learning Struggle Signal", f"{st.session_state.cognitive_load:.2f}",
        help="Heuristic based on response time, incorrect attempts and hint requests; not a clinical measure.",
    )

    mastery_placeholder.metric(
        "Concept Mastery P(L)",
        f"{st.session_state.mastery_prob * 100:.1f}%"
    )
    mastery_progress_placeholder.progress(float(st.session_state.mastery_prob))

    # ========================================================
    # UPDATE STATE
    # ========================================================


    st.session_state.phase = (
        result.get(
            "phase",
            previous_phase
        )
    )

    st.session_state.prerequisite_needed = (
        result.get(
            "prerequisite_needed",
            False
        )
    )

    st.session_state.prerequisite_concept = (
        result.get(
            "prerequisite_concept",
            ""
        )
    )
    st.session_state.active_prerequisite = result.get("active_prerequisite", "")

    # ========================================================
    # SAVE RESPONSE
    # ========================================================

    if bot_response:

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": bot_response
            }
        )

        with st.chat_message(
            "assistant"
        ):
            render_response(
                bot_response
            )

        # Measure the student's time from the displayed tutor prompt, not
        # session start or time spent waiting for retrieval/model generation.
        if (
            result.get("ncert_context")
            and result.get("evaluation_status", "ok") == "ok"
            and bot_response == result.get("last_learning_prompt")
            and result["phase"] in {
                "TEACH", "SOCRATIC", "PREREQUISITE_CHECK", "ADAPTIVE_FALLBACK",
                "FEYNMAN", "COUNTERFACTUAL",
            }
            and learning_response_generated(bot_response)
        ):
            st.session_state.prompt_started_at = time.monotonic()

    # ========================================================
    # SOURCES
    # ========================================================

    show_sources(
        result.get(
            "sources",
            []
        )
    )

    # ========================================================
    # CONVERSATION MEMORY
    # ========================================================

    st.session_state.conversation += (

        f"\nStudent: {user_query}\n"
        f"Tutor: {bot_response}\n"

    )

# ============================================================
# ASSESSMENT BUTTON
# ============================================================

st.divider()

st.subheader(
    "🧪 Independent Assessment"
)

mastery = (
    st.session_state.mastery_prob
)

feynman_passed = (
    st.session_state.feynman_passed
)

counterfactual_passed = (
    st.session_state.counterfactual_passed
)

practice_ready = st.session_state.bkt_engine.ready_for_checkpoint(
    st.session_state.topic
)
practice_count = st.session_state.bkt_engine.correct_practice_count(
    st.session_state.topic
)
ready = (

    practice_ready

    and feynman_passed

    and counterfactual_passed

)


if ready:

    st.success(
        "The learning checkpoints are complete. "
        "You can start the independent assessment."
    )

    if st.button(
        "🚀 Start 10-Question Assessment",
        type="primary"
    ):

        # ----------------------------------------------------
        # Retrieve topic context
        # ----------------------------------------------------

        retrieval = (
            st.session_state
            .retriever
            .retrieve(

                st.session_state.topic,

                k=8

            )
        )

        if not retrieval["context"]:

            st.error(
                "The assessment cannot start because "
                "verified NCERT context could not be retrieved."
            )

        else:

            with st.spinner(
                "Generating independent assessment "
                "from verified NCERT material..."
            ):

                questions = (
                    st.session_state
                    .assessment_engine
                    .generate(

                        retrieval["context"],

                        st.session_state.topic,

                        count=10

                    )
                )

            if len(questions) < 5:

                st.error(
                    "The assessment could not be generated "
                    "safely from the verified curriculum. "
                    "No unsupported questions will be created."
                )

            else:

                st.session_state.assessment_questions = (
                    questions
                )

                st.session_state.assessment_index = 0

                st.session_state.assessment_results = []

                st.session_state.assessment_active = True

                st.session_state.test_canceled = False

                st.session_state.phase = (
                    "ASSESSMENT"
                )

                st.session_state.start_time = (
                    time.time()
                )

                st.session_state.attempts = 0

                st.session_state.consecutive_errors = 0
                st.session_state.repeated_hints = 0
                st.session_state.cognitive_load = 0.0

                st.rerun()

else:

    st.info(
        "Assessment unlocks after the student demonstrates "
        "sufficient mastery, passes the Feynman checkpoint, "
        "and passes the counterfactual checkpoint."
    )

    st.write(
        f"Mastery: "
        f"{mastery * 100:.1f}% "
        f"{'✓' if practice_ready else '—'}"
    )
    st.write(
        f"Distinct correct practice prompts: {practice_count}/"
        f"{st.session_state.bkt_engine.min_correct_practice}"
    )

    st.write(
        f"Feynman: "
        f"{'✓ Passed' if feynman_passed else '— Not passed'}"
    )

    st.write(
        f"Counterfactual: "
        f"{'✓ Passed' if counterfactual_passed else '— Not passed'}"
    )