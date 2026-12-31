"""Small deterministic physics prerequisite graph (not a complete curriculum)."""
import re
import networkx as nx


class PrerequisiteGraph:
    ALIASES = {
        "newtons second law": "newton's second law",
        "newton second law": "newton's second law",
        "newton's 2nd law": "newton's second law",
        "coulombs law": "coulomb's law",
        "coulomb law": "coulomb's law",
        "electric charges": "electric charge",
        "electric fields": "electric field",
        "vectors": "vectors",
    }

    def __init__(self):
        self.graph = nx.DiGraph()
        self.graph.add_edges_from([
            ("basic algebra", "newton's second law"),
            ("force", "newton's second law"),
            ("mass", "newton's second law"),
            ("vectors", "vector components"),
            ("vector components", "projectile motion"),
            ("basic kinematics", "projectile motion"),
            ("electric charge", "coulomb's law"),
            ("force", "coulomb's law"),
            ("coulomb's law", "electric field"),
            ("electric charge", "electric field"),
            ("vectors", "electric field"),
            ("electric field", "electric flux"),
            ("electric flux", "gauss's law"),
            ("electric charge", "gauss's law"),
            ("electric field", "electric potential"),
            ("electric potential", "capacitance"),
        ])
        if not nx.is_directed_acyclic_graph(self.graph):
            raise ValueError("Prerequisite graph must be acyclic")

    @staticmethod
    def normalize(text: str) -> str:
        return " ".join(text.casefold().replace("’", "'").split())

    def resolve(self, text: str, *, allow_phrase: bool = False) -> str | None:
        value = self.normalize(text)
        aliases = {**{node: node for node in self.graph}, **self.ALIASES}
        if value in aliases:
            return aliases[value]
        if allow_phrase:
            # Match a whole phrase, never a substring such as mass in massive.
            matches = [(alias, node) for alias, node in aliases.items()
                       if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", value)]
            if matches:
                return max(matches, key=lambda item: len(item[0]))[1]
        return None

    def prerequisites(self, concept: str) -> list[str]:
        node = self.resolve(concept, allow_phrase=True)
        return sorted(self.graph.predecessors(node)) if node else []

    def validated_prerequisite(self, concept: str, candidate: str) -> str | None:
        node = self.resolve(candidate)
        return node if node in self.prerequisites(concept) else None

    def is_known_prerequisite(self, concept: str, candidate: str) -> bool:
        return self.validated_prerequisite(concept, candidate) is not None
