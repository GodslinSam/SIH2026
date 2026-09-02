import networkx as nx


class PrerequisiteGraph:

    def __init__(self):

        self.graph = nx.DiGraph()

        self._build_default_graph()

    def _build_default_graph(self):

        edges = [

            (
                "basic algebra",
                "newton's second law"
            ),

            (
                "force",
                "newton's second law"
            ),

            (
                "mass",
                "newton's second law"
            ),

            (
                "vectors",
                "vector components"
            ),

            (
                "vector components",
                "projectile motion"
            ),

            (
                "basic kinematics",
                "projectile motion"
            ),

        ]

        self.graph.add_edges_from(
            edges
        )

    def prerequisites(
        self,
        concept: str
    ):

        concept = (
            concept
            .lower()
            .strip()
        )

        if concept not in self.graph:

            return []

        return list(
            self.graph.predecessors(
                concept
            )
        )

    def is_known_prerequisite(
        self,
        concept: str,
        candidate: str
    ) -> bool:

        return (
            candidate
            .lower()
            .strip()
            in self.prerequisites(
                concept
            )
        )