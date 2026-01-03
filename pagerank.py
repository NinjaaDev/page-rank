from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

Graph = Dict[str, List[str]]

DEFAULT_GRAPH: Graph = {
    "Home": ["Products", "About", "Blog"],
    "Products": ["Home", "Pricing"],
    "Pricing": ["Home"],
    "Blog": ["Products", "Pricing", "Article"],
    "Article": ["Pricing"],
    "About": ["Home", "Contact", "Legal"],
    "Contact": ["Home"],
    "Legal": [],
}


def collect_nodes(graph: Graph) -> List[str]:
    """Return a sorted list of every node mentioned in the graph."""
    nodes = set(graph)
    for destinations in graph.values():
        nodes.update(destinations)
    return sorted(nodes)


def build_transition_matrix(graph: Graph, nodes: Iterable[str]) -> List[List[float]]:
    """Return a column-stochastic matrix for PageRank updates."""
    node_order = list(nodes)
    index = {node: i for i, node in enumerate(node_order)}
    size = len(node_order)
    matrix = [[0.0 for _ in range(size)] for _ in range(size)]

    for source in node_order:
        outgoing = graph.get(source, [])
        if outgoing:
            probability = 1.0 / len(outgoing)
            for target in outgoing:
                matrix[index[target]][index[source]] = probability
        else:
            # Dangling nodes share their weight uniformly.
            probability = 1.0 / size
            for target in node_order:
                matrix[index[target]][index[source]] = probability

    return matrix


def multiply_matrix_vector(matrix: List[List[float]], vector: List[float]) -> List[float]:
    """Simple matrix-vector multiplication helper."""
    return [
        sum(matrix[row][col] * vector[col] for col in range(len(vector)))
        for row in range(len(matrix))
    ]


def pagerank(
    graph: Graph,
    alpha: float = 0.85,
    max_iterations: int = 100,
    tolerance: float = 1e-6,
) -> Tuple[Dict[str, float], int]:
    nodes = collect_nodes(graph)
    size = len(nodes)
    transition = build_transition_matrix(graph, nodes)
    scores = [1.0 / size for _ in range(size)]

    for iteration in range(1, max_iterations + 1):
        next_scores = multiply_matrix_vector(transition, scores)
        next_scores = [alpha * value + (1.0 - alpha) / size for value in next_scores]

        delta = max(abs(next_scores[i] - scores[i]) for i in range(size))
        scores = next_scores
        if delta < tolerance:
            break

    return {node: scores[i] for i, node in enumerate(nodes)}, iteration


def display_results(scores: Dict[str, float], iterations: int, top_k: int = 3) -> None:
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    width = max(len(node) for node in scores)
    print("Final PageRank scores (after", iterations, "iterations):")
    for node, score in ordered:
        print(f"  {node:<{width}} : {score:.4f}")

    print("\nMost important pages:")
    for node, score in ordered[:top_k]:
        print(f"  - {node} (score={score:.4f})")


def load_graph_from_json(path: Path) -> Graph:
    """Load an adjacency list encoded as JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("JSON graph must map nodes to lists of destinations")
    graph: Graph = {}
    for node, destinations in data.items():
        if isinstance(destinations, list):
            graph[str(node)] = [str(target) for target in destinations]
        else:
            raise ValueError(f"Node '{node}' must map to a list of destinations")
    return graph


def load_graph_from_csv(path: Path) -> Graph:
    """Load directed edges from a CSV with two columns: source,target."""
    graph: Graph = {}
    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.reader(csv_file)
        for row in reader:
            if not row:
                continue
            if row[0].strip().startswith("#"):
                continue
            if len(row) < 2:
                raise ValueError("CSV rows must provide at least source and target columns")
            source, target = row[0].strip(), row[1].strip()
            if source:
                graph.setdefault(source, []).append(target)
            if target and target not in graph:
                graph[target] = []
    return graph


def load_graph(path: Path, format_hint: str = "auto") -> Graph:
    """Load a graph using JSON or CSV depending on the provided hint."""
    hint = format_hint.lower()
    if hint == "auto":
        suffix = path.suffix.lower()
        if suffix == ".json":
            hint = "json"
        elif suffix == ".csv":
            hint = "csv"
        else:
            raise ValueError("Cannot infer format; please pass --format json|csv")

    if hint == "json":
        return load_graph_from_json(path)
    if hint == "csv":
        return load_graph_from_csv(path)
    raise ValueError("Unsupported graph format. Use 'json' or 'csv'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple PageRank demo")
    parser.add_argument("--graph", type=Path, help="Path to a JSON or CSV file describing the graph")
    parser.add_argument(
        "--format",
        choices=("auto", "json", "csv"),
        default="auto",
        help="Force the graph format (defaults to file extension)",
    )
    parser.add_argument("--alpha", type=float, default=0.85, help="Random-surfer retention probability")
    parser.add_argument("--max-iterations", type=int, default=100, help="Maximum PageRank iterations")
    parser.add_argument("--tolerance", type=float, default=1e-6, help="Convergence threshold")
    parser.add_argument("--top-k", type=int, default=4, help="How many top pages to highlight")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.graph:
        graph = load_graph(args.graph, args.format)
        print(f"Loaded graph from {args.graph}")
    else:
        graph = DEFAULT_GRAPH
        print("Using built-in demo graph")

    print("Directed edges:")
    for source, destinations in graph.items():
        targets = ", ".join(destinations) if destinations else "(aucun lien sortant)"
        print(f"  {source} -> {targets}")

    scores, iterations = pagerank(
        graph,
        alpha=args.alpha,
        max_iterations=args.max_iterations,
        tolerance=args.tolerance,
    )
    display_results(scores, iterations, top_k=args.top_k)


if __name__ == "__main__":
    main()
