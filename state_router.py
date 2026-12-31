from typing import Literal, TypedDict

from langgraph.graph import END, StateGraph

from bkt_engine import BKTEngine
from cognitive_load import update_tutoring_signals
from evaluator import GroundedEvaluator
from prerequisite_graph import PrerequisiteGraph
from rag_engine import NCERTRetriever
from teaching_engine import PedagogicalEngine


# ============================================================
# SESSION STATE
# ============================================================

class SessionState(
    TypedDict,
    total=False
):

    student_query: str

    topic: str

    ncert_context: str

    sources: list

    phase: str

    intent: str

    prerequisite_needed: bool

    prerequisite_concept: str
    active_prerequisite: str

    cognitive_load: float

    attempts: int
    consecutive_errors: int
    repeated_hints: int
    response_elapsed_seconds: float

    mastery_prob: float

    bkt_engine: BKTEngine

    last_learning_prompt: str
    last_learning_context: str
    evaluation_status: str

    feynman_passed: bool

    counterfactual_passed: bool

    correct_enough: bool

    response: str

    conversation: str


retriever = NCERTRetriever()

teacher = PedagogicalEngine()

evaluator = GroundedEvaluator()
prerequisites = PrerequisiteGraph()


# ============================================================
# RAG NODE
# ============================================================

def retrieve_node(
    state: SessionState
):

    topic = state.get(
        "topic",
        ""
    )

    student_query = state.get(
        "student_query",
        ""
    )

    previous_prompt = state.get("last_learning_prompt", "")
    # Short answers alone are poor retrieval queries. Preserve topic and
    # previous question for retrieval while bounding the extra prompt length.
    retrieval_query = f"{topic}\n{previous_prompt[-800:]}\n{student_query}"

    result = retriever.retrieve(
        retrieval_query,
        k=5
    )

    state["ncert_context"] = (
        result["context"]
    )

    state["sources"] = (
        result["sources"]
    )

    return state


# ============================================================
# STUDENT ANALYSIS
# ============================================================

def analyze_node(
    state: SessionState
):

    phase = state.get(
        "phase",
        "INITIAL"
    )

    state["evaluation_status"] = "ok"

    # No evidence can be evaluated if retrieval failed. Checkpoint
    # responses are evaluated by their dedicated node, not twice.
    if not state.get("ncert_context") or phase in {
        "FEYNMAN", "COUNTERFACTUAL", "FEYNMAN_PENDING",
        "COUNTERFACTUAL_PENDING", "ASSESSMENT_READY",
    }:
        return state

    # The first student message MUST result
    # in teaching, regardless of intent.
    if phase == "INITIAL":

        state["intent"] = (
            "EXPLAIN_CONCEPT"
        )

        return state

    # A generation failure or an old session without a saved question
    # cannot provide an identifiable answer attempt. Generate a new prompt.
    if not state.get("last_learning_prompt") or not state.get("last_learning_context"):
        state["intent"] = "OTHER"
        return state

    result = evaluator.analyze_turn(

        state["last_learning_context"],

        state.get(
            "topic",
            ""
        ),

        phase,

        state.get(
            "student_query",
            ""
        ),
        question=state["last_learning_prompt"],
    )

    state["evaluation_status"] = result.status
    if result.status != "ok":
        return state

    state["intent"] = result.intent

    state["prerequisite_needed"] = (
        result.prerequisite_needed
    )

    state["prerequisite_concept"] = (
        result.prerequisite_concept
    )

    state["correct_enough"] = (
        result.correct_enough
    )

    # Update the struggle heuristic using this turn's evaluation before
    # routing. A normal doubt is not an incorrect answer.
    if result.intent in {"ANSWER_ATTEMPT", "HAS_DOUBT", "READY"}:
        state.update(update_tutoring_signals(
            attempts=state.get("attempts", 0),
            consecutive_errors=state.get("consecutive_errors", 0),
            repeated_hints=state.get("repeated_hints", 0),
            elapsed_seconds=state.get("response_elapsed_seconds", 0.0),
            intent=result.intent, correct=result.correct_enough,
            student_message=state.get("student_query", ""),
        ))

    # Update mastery before the conditional edge chooses the next lesson.
    if phase == "SOCRATIC" and result.intent == "ANSWER_ATTEMPT":
        state["mastery_prob"] = state["bkt_engine"].observe_practice(
            state["topic"], state.get("last_learning_prompt", ""),
            result.correct_enough,
        )

    if phase == "PREREQUISITE_CHECK" and result.intent == "ANSWER_ATTEMPT":
        active = state.get("active_prerequisite", "")
        if active:
            # Prerequisite practice is separate evidence for that concept.
            state["bkt_engine"].observe_practice(
                active, state.get("last_learning_prompt", ""), result.correct_enough
            )

    return state


# ============================================================
# FEYNMAN / COUNTERFACTUAL EVALUATION
# ============================================================

def record_mastery(state: SessionState, correct: bool):
    """Record one observation in the per-session BKT engine."""
    engine = state["bkt_engine"]
    state["mastery_prob"] = engine.update(state["topic"], correct)


def evaluate_checkpoint_node(
    state: SessionState
):

    phase = state.get(
        "phase"
    )

    if not state.get("ncert_context"):
        return state

    if phase in {"FEYNMAN", "COUNTERFACTUAL"} and (
        not state.get("last_learning_prompt") or not state.get("last_learning_context")
    ):
        state["phase"] = phase + "_PENDING"
        return state

    if phase == "FEYNMAN":

        result = evaluator.evaluate_feynman(

            state["last_learning_context"],

            state.get(
                "topic",
                ""
            ),

            state.get(
                "student_query",
                ""
            ),
            question=state["last_learning_prompt"],
        )

        state["evaluation_status"] = result.status
        if result.status != "ok":
            return state

        state["feynman_passed"] = result.passed
        # A new Feynman attempt invalidates any earlier counterfactual pass.
        state["counterfactual_passed"] = False
        record_mastery(state, state["feynman_passed"])

    elif phase == "COUNTERFACTUAL":

        result = evaluator.evaluate_counterfactual(

            state["last_learning_context"],

            state.get(
                "topic",
                ""
            ),

            state.get(
                "student_query",
                ""
            ),
            question=state["last_learning_prompt"],
        )

        state["evaluation_status"] = result.status
        if result.status != "ok":
            return state

        state["counterfactual_passed"] = result.passed
        record_mastery(state, state["counterfactual_passed"])

    return state


# ============================================================
# ROUTER
# ============================================================

def route_after_analysis(
    state: SessionState
) -> Literal[
    "teach",
    "socratic",
    "prerequisite",
    "adaptive_fallback",
    "feynman",
    "counterfactual",
    "stop",
]:

    phase = state.get(
        "phase",
        "INITIAL"
    )

    # --------------------------------------------------------
    # RAG failure
    # --------------------------------------------------------

    if not state.get(
        "ncert_context"
    ):

        return "stop"

    # --------------------------------------------------------
    if state.get("evaluation_status", "ok") != "ok":
        return "stop"

    # A model failure while generating a checkpoint must not turn the
    # student's next message into an answer to a question they never saw.
    if phase == "FEYNMAN_PENDING":
        return "feynman"
    if phase == "COUNTERFACTUAL_PENDING":
        return "counterfactual"
    if phase == "ASSESSMENT_READY":
        return "stop"

    # FIRST TURN
    # --------------------------------------------------------

    if phase == "INITIAL":

        return "teach"

    # --------------------------------------------------------
    # AFTER INITIAL TEACHING
    # --------------------------------------------------------

    if phase == "TEACH":

        if state.get(
            "prerequisite_needed",
            False
        ):

            return "prerequisite"

        return "socratic"

    # --------------------------------------------------------
    # SOCRATIC
    # --------------------------------------------------------

    if phase == "SOCRATIC":

        # Cognitive overload has priority.
        if (
            state.get(
                "cognitive_load",
                0.0
            )
            >= 0.75
        ):

            return "adaptive_fallback"

        if state.get(
            "prerequisite_needed",
            False
        ):

            return "prerequisite"

        # Only move to Feynman after
        # sufficient mastery.
        if state["bkt_engine"].ready_for_checkpoint(state["topic"]):

            return "feynman"

        return "socratic"

    # --------------------------------------------------------
    # PREREQUISITE CHECK
    # --------------------------------------------------------

    if phase == "PREREQUISITE_CHECK":
        if state.get("cognitive_load", 0.0) >= 0.75:
            return "adaptive_fallback"
        if state.get("prerequisite_needed"):
            return "prerequisite"
        if state.get("active_prerequisite") and (
            state.get("intent") != "ANSWER_ATTEMPT" or not state.get("correct_enough")
        ):
            return "prerequisite"
        return "socratic"

    # --------------------------------------------------------
    # ADAPTIVE FALLBACK
    # --------------------------------------------------------

    if phase == "ADAPTIVE_FALLBACK":

        return "socratic"

    # --------------------------------------------------------
    # FEYNMAN
    # --------------------------------------------------------

    if phase == "FEYNMAN":

        if state.get(
            "feynman_passed",
            False
        ):

            return "counterfactual"

        return "socratic"

    # --------------------------------------------------------
    # COUNTERFACTUAL
    # --------------------------------------------------------

    if phase == "COUNTERFACTUAL":

        if state.get(
            "counterfactual_passed",
            False
        ) and state.get("feynman_passed", False) and state["bkt_engine"].ready_for_checkpoint(state["topic"]):

            return "stop"

        return "socratic"

    return "stop"


# ============================================================
# TEACH
# ============================================================

def teach_node(
    state: SessionState
):

    state["response"] = (
        teacher.teach_concept(

            state[
                "ncert_context"
            ],

            state[
                "topic"
            ],
        )
    )

    state["phase"] = "TEACH"
    remember_learning_prompt(state)

    return state


# ============================================================
# SOCRATIC
# ============================================================

def socratic_node(
    state: SessionState
):

    response = teacher.socratic(

        state[
            "ncert_context"
        ],

        state[
            "topic"
        ],

        state.get(
            "student_query",
            ""
        ),

        state.get(
            "conversation",
            ""
        ),
    )

    # --------------------------------------------------------
    # Detect prerequisite signal
    # --------------------------------------------------------

    state["active_prerequisite"] = ""
    marker = "PREREQUISITE_NEEDED:"
    if marker in response:
        visible, _, suffix = response.partition(marker)
        suggested = suffix.strip().splitlines()
        candidate = prerequisites.validated_prerequisite(
            state["topic"], suggested[0] if suggested else ""
        )
        if candidate:
            state["prerequisite_needed"] = True
            state["prerequisite_concept"] = candidate
            return prerequisite_node(state)
        response = visible.strip()
        if not response:
            state["response"] = "I could not identify a supported prerequisite. Please ask a follow-up about the concept."
            state["phase"] = "SOCRATIC"
            state["prerequisite_needed"] = False
            state["prerequisite_concept"] = ""
            state["last_learning_prompt"] = ""
            state["last_learning_context"] = ""
            return state
    state["response"] = response
    state["phase"] = "SOCRATIC"
    state["prerequisite_needed"] = False
    state["prerequisite_concept"] = ""

    remember_learning_prompt(state)
    return state


# ============================================================
# PREREQUISITE
# ============================================================

def prerequisite_node(
    state: SessionState
):

    candidate = state.get("prerequisite_concept") or state.get("active_prerequisite")
    previous = state.get("active_prerequisite") or state["topic"]
    prerequisite = (
        candidate if candidate and candidate == state.get("active_prerequisite")
        else prerequisites.validated_prerequisite(previous, candidate or "")
    )
    state["prerequisite_needed"] = False
    state["prerequisite_concept"] = ""
    if not prerequisite:
        state["active_prerequisite"] = ""
        return socratic_node(state)

    retrieval = retriever.retrieve(prerequisite, k=5)
    state["ncert_context"] = retrieval.get("context", "")
    state["sources"] = retrieval.get("sources", [])
    if not state["ncert_context"]:
        state["response"] = "I could not retrieve NCERT evidence for this prerequisite. Please try again or ask about the main topic."
        state["active_prerequisite"] = ""
        state["phase"] = "SOCRATIC"
        state["last_learning_prompt"] = ""
        state["last_learning_context"] = ""
        return state

    state["response"] = teacher.teach_prerequisite(
        state["ncert_context"], prerequisite
    )
    state["active_prerequisite"] = prerequisite
    state["phase"] = "PREREQUISITE_CHECK"
    remember_learning_prompt(state)

    return state


# ============================================================
# ADAPTIVE FALLBACK
# ============================================================

def adaptive_fallback_node(
    state: SessionState
):

    state["response"] = (
        teacher.adaptive_fallback(

            state[
                "ncert_context"
            ],

            state[
                "topic"
            ],
        )
    )

    if learning_response_generated(state["response"]):
        state["phase"] = "ADAPTIVE_FALLBACK"
        state["active_prerequisite"] = ""
        # Start a fresh support streak only after a simpler lesson was
        # generated, so stale overload cannot immediately re-trigger it.
        state["attempts"] = 0
        state["consecutive_errors"] = 0
        state["repeated_hints"] = 0
        state["cognitive_load"] = 0.0

    remember_learning_prompt(state)
    return state


# ============================================================
# FEYNMAN
# ============================================================

def learning_response_generated(response: str) -> bool:
    """Recognize the teaching engine's failure response, not a question."""
    return bool(response and response.strip()) and not response.startswith(
        "I could not generate a response safely"
    ) and not response.startswith("I do not have enough verified NCERT context")


def remember_learning_prompt(state: SessionState):
    """Pair each displayed challenge with the evidence used to generate it."""
    response = state.get("response", "")
    if learning_response_generated(response):
        state["last_learning_prompt"] = response
        state["last_learning_context"] = state.get("ncert_context", "")
    else:
        state["last_learning_prompt"] = ""
        state["last_learning_context"] = ""


def feynman_node(
    state: SessionState
):

    state["response"] = (
        teacher.feynman(

            state[
                "ncert_context"
            ],

            state[
                "topic"
            ],
        )
    )

    remember_learning_prompt(state)
    if learning_response_generated(state["response"]):
        state["phase"] = "FEYNMAN"
    else:
        state["phase"] = "FEYNMAN_PENDING"
        state["response"] = (
            "I could not generate the Feynman checkpoint. "
            "Send a message to retry; your mastery has been preserved."
        )

    return state


# ============================================================
# COUNTERFACTUAL
# ============================================================

def counterfactual_node(
    state: SessionState
):

    state["response"] = (
        teacher.counterfactual(

            state[
                "ncert_context"
            ],

            state[
                "topic"
            ],
        )
    )

    remember_learning_prompt(state)
    if learning_response_generated(state["response"]):
        state["phase"] = "COUNTERFACTUAL"
    else:
        state["phase"] = "COUNTERFACTUAL_PENDING"
        state["response"] = (
            "I could not generate the counterfactual checkpoint. "
            "Send a message to retry; your mastery has been preserved."
        )

    return state


# ============================================================
# STOP
# ============================================================

def stop_node(
    state: SessionState
):

    if not state.get(
        "ncert_context"
    ):

        state["response"] = (
            "I could not retrieve enough "
            "verified NCERT context for this request. "
            "I will not invent an answer."
        )

    elif state.get("evaluation_status", "ok") != "ok":
        state["response"] = (
            "I could not reliably evaluate your answer to the previous question. "
            "Your mastery and checkpoint progress are unchanged. "
            "Please try submitting your answer again or clarify your reasoning."
        )

    elif (
        state.get("phase")
        == "COUNTERFACTUAL"
        and state.get(
            "counterfactual_passed",
            False
        )
    ):

        state["phase"] = "ASSESSMENT_READY"
        state["response"] = (
            "Good. You passed the counterfactual "
            "reasoning checkpoint. Your concept is "
            "now ready for the independent assessment."
        )

    elif state.get("phase") == "ASSESSMENT_READY":
        state["response"] = (
            "Your learning checkpoints are complete. "
            "You can start the independent assessment below."
        )

    return state


def route_analysis_node(state: SessionState):
    # Retrieval failure must not invalidate checkpoints or mastery.
    if not state.get("ncert_context"):
        return "stop"
    if state.get("phase") in {"FEYNMAN", "COUNTERFACTUAL"}:
        return "evaluate_checkpoint"
    return route_after_analysis(state)


# ============================================================
# LANGGRAPH
# ============================================================

workflow = StateGraph(
    SessionState
)

workflow.add_node(
    "retrieve",
    retrieve_node
)

workflow.add_node(
    "analyze",
    analyze_node
)

workflow.add_node(
    "evaluate_checkpoint",
    evaluate_checkpoint_node
)

workflow.add_node(
    "teach",
    teach_node
)

workflow.add_node(
    "socratic",
    socratic_node
)

workflow.add_node(
    "prerequisite",
    prerequisite_node
)

workflow.add_node(
    "adaptive_fallback",
    adaptive_fallback_node
)

workflow.add_node(
    "feynman",
    feynman_node
)

workflow.add_node(
    "counterfactual",
    counterfactual_node
)

workflow.add_node(
    "stop",
    stop_node
)


workflow.set_entry_point(
    "retrieve"
)

workflow.add_edge(
    "retrieve",
    "analyze"
)


# ------------------------------------------------------------
# ANALYSIS ROUTER
# ------------------------------------------------------------

workflow.add_conditional_edges(

    "analyze",

    route_analysis_node,

    {
        "evaluate_checkpoint":
            "evaluate_checkpoint",

        "teach":
            "teach",

        "socratic":
            "socratic",

        "prerequisite":
            "prerequisite",

        "adaptive_fallback":
            "adaptive_fallback",

        "feynman":
            "feynman",

        "counterfactual":
            "counterfactual",

        "stop":
            "stop",
    },
)


# ------------------------------------------------------------
# CHECKPOINT ROUTER
# ------------------------------------------------------------

workflow.add_conditional_edges(

    "evaluate_checkpoint",

    route_after_analysis,

    {
        "teach":
            "teach",

        "socratic":
            "socratic",

        "prerequisite":
            "prerequisite",

        "adaptive_fallback":
            "adaptive_fallback",

        "feynman":
            "feynman",

        "counterfactual":
            "counterfactual",

        "stop":
            "stop",
    },
)


# ------------------------------------------------------------
# TERMINAL EDGES
# ------------------------------------------------------------

for node in [

    "teach",

    "socratic",

    "prerequisite",

    "adaptive_fallback",

    "feynman",

    "counterfactual",

    "stop",

]:

    workflow.add_edge(
        node,
        END
    )


app = workflow.compile()