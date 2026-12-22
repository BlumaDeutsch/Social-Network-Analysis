import pandas as pd
from pathlib import Path
import json
import networkx as nx
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
import random


def get_data():
    DATA_DIR = Path("../anonymous_60k_user_info") # מיקום התיקייה שבה נמצאים קבצי הנתונים

    ACCOUNTS_FILE = DATA_DIR / "accounts_info_60k_anonymized.csv" # מיקום קובץ המידע על כל המשתמשים
    LABELS_FILE = DATA_DIR / "12k_labeled_anonymized.csv" # מיקום קובץ התוויות של חלק מהמשתמשים
    EDGES_FILE = DATA_DIR / "edge_60k_anonymized.csv" # מיקום קובץ הקשרים בין כל המשתמשים
    USER_POSTS_FILE = DATA_DIR / "user_posts_60k_anonymized.json" # מיקום קובץ הפוסטים של כל המשתמשים


    with open(USER_POSTS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)


    accounts = pd.read_csv(ACCOUNTS_FILE)
    labels = pd.read_csv(LABELS_FILE)
    edges = pd.read_csv(EDGES_FILE)
    user_posts = pd.DataFrame([
        {"user_id": user_id, **post}
        for user_id, posts in data.items()
        for post in posts
    ])

    return accounts, labels, edges, user_posts


def get_information_structure():
    accounts, labels, edges, user_posts = get_data()

    information_structure = {
        "accounts": {
            "shape": accounts.shape,
            "col_types": accounts.dtypes.apply(lambda x: x.name).to_dict(),
            "missing_values": accounts.isnull().sum().to_dict(),
        },
        "labels": {
            "shape": labels.shape,
            "col_types": labels.dtypes.apply(lambda x: x.name).to_dict(),
            "missing_values": labels.isnull().sum().to_dict(),
        },
        "edges": {
            "shape": edges.shape,
            "col_types": edges.dtypes.apply(lambda x: x.name).to_dict(),
            "missing_values": edges.isnull().sum().to_dict(),
        },
        "user_posts": {
            "shape": user_posts.shape,
            "col_types": user_posts.dtypes.apply(lambda x: x.name).to_dict(),
            "missing_values": user_posts.isnull().sum().to_dict(),
        }
    }

    return information_structure


def create_network_graph(edges):

    network = nx.from_pandas_edgelist(
        edges,
        source="source",
        target="target",
        edge_attr="relation",
        create_using=nx.DiGraph() # גרף מכוון
    )

    return network


def find_largest_connected_component(network):

    largest_component = max(
        nx.weakly_connected_components(network),
        key=len
    )

    largest_network = network.subgraph(largest_component).copy()

    return largest_network


def add_user_labels(network, accounts_df, labels_df):

    label_mapping = {
        0: "Human",
        1: "Bot",
        2: "Uncertain",
        3: "NotFound"
    }

    accounts = accounts_df.set_index("acct")["bot"].to_dict()
    labels = dict(zip(labels_df["acct"], labels_df["label"]))

    for node in network.nodes():

        network.nodes[node]["bot_flag"] = accounts.get(node, None)

        manual_label = labels.get(node)

        network.nodes[node]["manual_label"] = (
            label_mapping[manual_label]
            if manual_label is not None
            else "Unknown"
        )

    return network


def analyze_user_labels(network):

    nodes = list(network.nodes(data=True))

    bot_flags = Counter(
        data["bot_flag"] for _, data in nodes
    )

    manual_labels = Counter(
        data["manual_label"] for _, data in nodes
    )

    print("Mastodon bot flag:")
    for label, count in bot_flags.items():
        print(f"{label}: {count:,}")

    print("\nManual labels:")
    for label, count in manual_labels.items():
        print(f"{label}: {count:,}")


def calculate_edge_types(G, label_attribute):
    counts = {
        "Human → Human": 0,
        "Human → Bot": 0,
        "Bot → Human": 0,
        "Bot → Bot": 0
    }

    for source, target in G.edges():
        source_label = G.nodes[source].get(label_attribute)
        target_label = G.nodes[target].get(label_attribute)

        if label_attribute == "bot_flag":
            source_label = "Bot" if source_label is True else "Human" if source_label is False else "Unknown"
            target_label = "Bot" if target_label is True else "Human" if target_label is False else "Unknown"

        if source_label not in ("Human", "Bot") or target_label not in ("Human", "Bot"):
            continue

        counts[f"{source_label} → {target_label}"] += 1

    human_total = counts["Human → Human"] + counts["Human → Bot"]
    bot_total = counts["Bot → Human"] + counts["Bot → Bot"]

    percentages = {
        edge: counts[edge] / total * 100 if total else 0
        for edge, total in [
            ("Human → Human", human_total),
            ("Human → Bot", human_total),
            ("Bot → Human", bot_total),
            ("Bot → Bot", bot_total)
        ]
    }

    return counts, percentages


def check_small_world(network, random_graphs=5, sample_size=50):
    network = network.to_undirected()
    largest_component = max(nx.connected_components(network), key=len)
    network = network.subgraph(largest_component).copy()

    print("Calculating network metrics...", flush=True)

    clustering_coefficient = nx.average_clustering(network)

    def sampled_path_length(graph):
        nodes = random.sample(
            list(graph.nodes()),
            min(sample_size, graph.number_of_nodes())
        )
        distances = []

        for node in nodes:
            paths = nx.single_source_shortest_path_length(graph, node)
            distances.extend(
                distance for target, distance in paths.items()
                if target != node
            )

        return np.mean(distances)

    average_path_length = sampled_path_length(network)

    print("Generating random networks...", flush=True)

    random_clustering = []
    random_path_lengths = []

    for i in range(random_graphs):
        random_network = nx.gnm_random_graph(
            network.number_of_nodes(),
            network.number_of_edges()
        )

        largest_random_component = max(
            nx.connected_components(random_network), key=len
        )
        random_network = random_network.subgraph(
            largest_random_component
        ).copy()

        random_clustering.append(nx.average_clustering(random_network))
        random_path_lengths.append(sampled_path_length(random_network))

        print(f"Random network {i + 1}/{random_graphs} completed", flush=True)

    average_random_clustering = np.mean(random_clustering)
    average_random_path_length = np.mean(random_path_lengths)

    small_world_sigma = (
        clustering_coefficient / average_random_clustering
    ) / (
        average_path_length / average_random_path_length
    ) if average_random_clustering > 0 else float("inf")

    print(f"\nClustering Coefficient: {clustering_coefficient:.4f}")
    print(f"Average Path Length (sampled): {average_path_length:.4f}")
    print(f"Random Clustering: {average_random_clustering:.4f}")
    print(f"Random Path Length (sampled): {average_random_path_length:.4f}")
    print(f"Small-World Sigma: {small_world_sigma:.4f}")
    # Clustering Coefficient: 0.2190
    # Average Path Length (sampled): 3.5167
    # Random Clustering: 0.0008
    # Random Path Length (sampled): 3.1021
    # Small-World Sigma: 246.2970

    return small_world_sigma


def compare_centrality(network, top_n=5):
    network = network.to_undirected()
    largest_component = max(
        nx.connected_components(network), key=len
    )
    network = network.subgraph(largest_component).copy()

    degree = nx.degree_centrality(network)
    top_nodes = sorted(
        degree, key=degree.get, reverse=True
    )[:top_n]

    betweenness = nx.betweenness_centrality(
        network, k=min(100, network.number_of_nodes()), seed=42
    )
    closeness = nx.closeness_centrality(network)

    results = pd.DataFrame({
        "Node": top_nodes,
        "Degree": [degree[node] for node in top_nodes],
        "Betweenness": [betweenness[node] for node in top_nodes],
        "Closeness": [closeness[node] for node in top_nodes]
    })

    print(results.to_string(index=False))
    return results
