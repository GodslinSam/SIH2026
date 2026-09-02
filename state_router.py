from typing import Literal, TypedDict

from langgraph.graph import END, StateGraph

from evaluator import GroundedEvaluator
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

    cognitive_load: float

    mastery_prob: float

    feynman_passed: bool

    counterfactual_passed: bool

    correct_enough: bool

    response: str

    conversation: str


retriever = NCERTRetriever()

teacher = PedagogicalEngine()

evaluator = GroundedEvaluator()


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

    retrieval_query = (
        f"{topic}\n"
        f"{student_query}"
    )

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

    # The first student message MUST result
    # in teaching, regardless of intent.
    if phase == "INITIAL":

        state["intent"] = (
            "EXPLAIN_CONCEPT"
        )

        return state

    result = evaluator.analyze_turn(

        state.get(
            "ncert_context",
            ""
        ),

        state.get(
            "topic",
            ""
        ),

        phase,

        state.get(
            "student_query",
            ""
        ),
    )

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

    return state


# ============================================================
# FEYNMAN / COUNTERFACTUAL EVALUATION
# ============================================================

def evaluate_checkpoint_node(
    state: SessionState
):

    phase = state.get(
        "phase"
    )

    if phase == "FEYNMAN":

        result = evaluator.evaluate_feynman(

            state.get(
                "ncert_context",
                ""
            ),

            state.get(
                "topic",
                ""
            ),

            state.get(
                "student_query",
                ""
            ),
        )

        state["feynman_passed"] = (
            result.passed
            and result.confidence >= 0.60
        )

    elif phase == "COUNTERFACTUAL":

        result = evaluator.evaluate_counterfactual(

            state.get(
                "ncert_context",
                ""
            ),

            state.get(
                "topic",
                ""
            ),

            state.get(
                "student_query",
                ""
            ),
        )

        state["counterfactual_passed"] = (
            result.passed
            and result.confidence >= 0.60
        )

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
        if (
            state.get(
                "mastery_prob",
                0.50
            )
            >= 0.80
        ):

            return "feynman"

        return "socratic"

    # --------------------------------------------------------
    # PREREQUISITE CHECK
    # --------------------------------------------------------

    if phase == "PREREQUISITE_CHECK":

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

        if (
            state.get(
                "mastery_prob",
                0.50
            )
            >= 0.80
        ):

            return "feynman"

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
        ):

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

    if "PREREQUISITE_NEEDED:" in response:

        prerequisite = (
            response
            .split(
                "PREREQUISITE_NEEDED:",
                1
            )[1]
            .strip()
            .splitlines()[0]
        )

        state[
            "prerequisite_needed"
        ] = True

        state[
            "prerequisite_concept"
        ] = prerequisite

        state["response"] = (
            teacher.teach_prerequisite(

                state[
                    "ncert_context"
                ],

                prerequisite
            )
        )

        state["phase"] = (
            "PREREQUISITE_CHECK"
        )

    else:

        state["response"] = response

        state["phase"] = (
            "SOCRATIC"
        )

    return state


# ============================================================
# PREREQUISITE
# ============================================================

def prerequisite_node(
    state: SessionState
):

    prerequisite = (
        state.get(
            "prerequisite_concept",
            ""
        )
        .strip()
    )

    state["response"] = (
        teacher.teach_prerequisite(

            state[
                "ncert_context"
            ],

            prerequisite
        )
    )

    state["phase"] = (
        "PREREQUISITE_CHECK"
    )

    state[
        "prerequisite_needed"
    ] = False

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

    state["phase"] = (
        "ADAPTIVE_FALLBACK"
    )

    return state


# ============================================================
# FEYNMAN
# ============================================================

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

    state["phase"] = (
        "FEYNMAN"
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

    state["phase"] = (
        "COUNTERFACTUAL"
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

    elif (
        state.get("phase")
        == "COUNTERFACTUAL"
        and state.get(
            "counterfactual_passed",
            False
        )
    ):

        state["response"] = (
            "Good. You passed the counterfactual "
            "reasoning checkpoint. Your concept is "
            "now ready for the independent assessment."
        )

    return state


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

    lambda state:

        (
            "evaluate_checkpoint"

            if state.get(
                "phase"
            )
            in {
                "FEYNMAN",
                "COUNTERFACTUAL"
            }

            else route_after_analysis(
                state
            )
        ),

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