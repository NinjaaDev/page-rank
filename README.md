PageRank Algorithm

This project implements the PageRank algorithm to calculate the importance of pages within a network of links. It can load a graph from either JSON or CSV files, and uses the power iteration method to compute the PageRank scores.

Prerequisites

Before running the program, make sure you have Python installed on your machine. If not, you can download it from python.org
.

Required Libraries

The project relies on a few libraries that come pre-installed with Python, so you won’t need to install anything extra. These libraries are:

json: for loading graph data from JSON files.

csv: for loading graph data from CSV files.

argparse: for handling command-line arguments.

Provided Files

The project includes several important files:

pagerank.py: This is the main Python script that runs the PageRank algorithm.

graph.csv: A CSV file containing the graph represented as source-target pairs (directed edges).

graph.json: A JSON file representing the same graph, but in an adjacency list format.

Project Structure

Here’s a quick look at the folder structure of the project:

PageRank/
│
├── graph.csv # CSV file with graph edges
├── graph.json # JSON file with graph edges
├── pagerank.py # The Python script that calculates the PageRank
└── README.md # This file!
# page-rank
