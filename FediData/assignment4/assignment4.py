import sys
import random
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

FEDIDATA_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(FEDIDATA_DIR))
from functions import create_network_graph, find_largest_connected_component, add_user_labels, calculate_edge_types

DATA_DIR = FEDIDATA_DIR.parent / "anonymous_60k_user_info"
OUTPUT_DIR = Path(__file__).resolve().parent


def power_law_beta(degrees, k_min):
    # Maximum likelihood estimate of the power-law exponent, for degrees >= k_min
    tail = np.array([k for k in degrees if k >= k_min])
    return 1 + len(tail) / np.sum(np.log(tail / (k_min - 0.5)))


def degree_probabilities(degrees):
    values, counts = np.unique(degrees, return_counts=True)
    return values, counts / counts.sum()


def plot_distributions(title, named_degrees, k_min):
    plt.figure(figsize=(8, 6))
    for name, (degrees, color, marker) in named_degrees.items():
        beta = power_law_beta(degrees, k_min)
        values, probabilities = degree_probabilities(degrees)
        plt.loglog(values, probabilities, marker, color=color, markersize=3, label=f"{name}  β={beta:.2f}")
        print(f"{title} | {name}: β = {beta:.2f}")
    plt.xlabel("Degree")
    plt.ylabel("Probability")
    plt.title(title)
    plt.legend()
    plt.savefig(OUTPUT_DIR / f"{title}.png")
    plt.show()


def mixed_preferential_attachment(n, r, delta, rho_red, rho_blue):
    # 0. Start with one red (node 0) and one blue (node 1) joined by delta parallel edges
    colors = ["red", "blue"]
    edges = [(0, 1)] * delta
    endpoints = [0, 1] * delta  # each node appears once per edge end -> random choice = preferential attachment
    for new_node in range(2, n):
        # 1. New node arrives with a random color
        color = "red" if random.random() < r else "blue"
        colors.append(color)
        rho = rho_red if color == "red" else rho_blue
        neighbors = []
        while len(neighbors) < delta:
            # 2. Select a neighbor by preferential attachment
            candidate = random.choice(endpoints)
            # 3. Same color: accept with rho, different color: accept with 1 - rho
            accept_probability = rho if colors[candidate] == color else 1 - rho
            if random.random() < accept_probability:
                neighbors.append(candidate)
        for neighbor in neighbors:
            edges.append((new_node, neighbor))
            endpoints += [new_node, neighbor]
    network = nx.MultiGraph(edges)
    nx.set_node_attributes(network, dict(enumerate(colors)), "color")
    return network


def degrees_by_color(network, color):
    return [degree for node, degree in network.degree() if network.nodes[node]["color"] == color]


# ---- Load the project network: red = Bot (minority), blue = Human ----
accounts = pd.read_csv(DATA_DIR / "accounts_info_60k_anonymized.csv", usecols=["acct", "bot"])
labels = pd.read_csv(DATA_DIR / "12k_labeled_anonymized.csv")
edges = pd.read_csv(DATA_DIR / "edge_60k_anonymized.csv")

directed_network = add_user_labels(find_largest_connected_component(create_network_graph(edges)), accounts, labels)
for node, data in directed_network.nodes(data=True):
    data["color"] = "red" if data["bot_flag"] is True else "blue"
network = directed_network.to_undirected()

all_degrees = [degree for _, degree in network.degree()]
red_degrees = degrees_by_color(network, "red")
blue_degrees = degrees_by_color(network, "blue")

node_count = network.number_of_nodes()
delta = round(network.number_of_edges() / node_count)  # edges per new node = m / n
print(f"Nodes: {node_count:,}  Edges: {network.number_of_edges():,}  δ = {delta}")

# ---- Q1: degree distribution and β of the whole network, Blue and Red ----
plot_distributions("Q1 - FediData degree distribution", {
    "Whole network": (all_degrees, "gray", "o"),
    "Blue (Human)": (blue_degrees, "blue", "o"),
    "Red (Bot)": (red_degrees, "red", "o"),
}, k_min=delta)

# ---- Q2: Preferential Attachment network with the same n and δ ----
pa_network = nx.barabasi_albert_graph(node_count, delta, seed=42)
plot_distributions("Q2 - FediData vs Preferential Attachment", {
    "FediData": (all_degrees, "gray", "o"),
    "PA model": ([d for _, d in pa_network.degree()], "green", "x"),
}, k_min=delta)

# ---- Q3: Mixed Preferential Attachment ----
red_rate = len(red_degrees) / node_count  # (a) r = fraction of red (Bot) nodes
red_degree_share = sum(red_degrees) / sum(all_degrees)  # chance that a PA candidate is red


def acceptance_rho(same_color_fraction, same_color_share):
    # Invert: observed same-color fraction = share*ρ / (share*ρ + (1-share)*(1-ρ))
    s, p = same_color_fraction, same_color_share
    return s * (1 - p) / (s * (1 - p) + p * (1 - s))


_, edge_percentages = calculate_edge_types(directed_network, "bot_flag")
rho_red = acceptance_rho(edge_percentages["Bot → Bot"] / 100, red_degree_share)
rho_blue = acceptance_rho(edge_percentages["Human → Human"] / 100, 1 - red_degree_share)
print(f"r = {red_rate:.4f}  δ = {delta}  red degree share = {red_degree_share:.4f}  ρR = {rho_red:.3f}  ρB = {rho_blue:.3f}")

random.seed(42)
mpa_network = mixed_preferential_attachment(node_count, red_rate, delta, rho_red, rho_blue)

# (c) + (d): distribution and β of each color, real vs synthetic
plot_distributions("Q3 - FediData vs MPA by color", {
    "FediData Blue": (blue_degrees, "blue", "o"),
    "MPA Blue": (degrees_by_color(mpa_network, "blue"), "cyan", "x"),
    "FediData Red": (red_degrees, "red", "o"),
    "MPA Red": (degrees_by_color(mpa_network, "red"), "orange", "x"),
}, k_min=delta)
