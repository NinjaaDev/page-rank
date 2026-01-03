import json
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure the project root is importable when running tests directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pagerank import (
    build_transition_matrix,
    collect_nodes,
    load_graph_from_csv,
    load_graph_from_json,
    pagerank,
)


class PageRankCoreTests(unittest.TestCase):
    def test_collect_nodes_includes_all_mentions(self) -> None:
        graph = {"A": ["B", "C"], "B": []}
        self.assertEqual(collect_nodes(graph), ["A", "B", "C"])

    def test_transition_matrix_handles_dangling_nodes(self) -> None:
        graph = {"A": ["B"], "B": []}
        nodes = collect_nodes(graph)
        matrix = build_transition_matrix(graph, nodes)
        # Column for dangling node 'B' should distribute uniformly.
        self.assertAlmostEqual(matrix[0][1], 0.5)
        self.assertAlmostEqual(matrix[1][1], 0.5)

    def test_pagerank_balanced_graph_converges_uniformly(self) -> None:
        graph = {"Left": ["Right"], "Right": ["Left"]}
        scores, _ = pagerank(graph, alpha=0.9, max_iterations=50, tolerance=1e-8)
        self.assertAlmostEqual(scores["Left"], 0.5, places=6)
        self.assertAlmostEqual(scores["Right"], 0.5, places=6)


class PageRankLoaderTests(unittest.TestCase):
    def test_load_graph_from_json(self) -> None:
        graph = {"S": ["T"], "T": []}
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "graph.json"
            path.write_text(json.dumps(graph), encoding="utf-8")
            loaded = load_graph_from_json(path)
        self.assertEqual(loaded, graph)

    def test_load_graph_from_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "graph.csv"
            path.write_text("S,T\nS,U\n", encoding="utf-8")
            loaded = load_graph_from_csv(path)
        self.assertEqual(loaded, {"S": ["T", "U"], "T": [], "U": []})


if __name__ == "__main__":
    unittest.main()
