import matplotlib.pyplot as plt
import networkx as nx


def show_network_graph(network):

    sub_nodes = list(network.nodes())[:500]
    sub_network = network.subgraph(sub_nodes)

    plt.figure(figsize=(14, 14))

    pos = nx.spring_layout(sub_network, seed=42)

    nx.draw(
        sub_network,
        pos,
        with_labels=False,
        node_size=30,
        node_color="skyblue",
        edge_color="gray",
        alpha=0.5,
        arrows=False
    )

    plt.title("FediData - 500 Users")
    plt.show()


def plot_edge_types(counts, percentages):
    import matplotlib.pyplot as plt

    edges = list(counts.keys())
    values = [percentages[edge] for edge in edges]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(edges, values)

    plt.ylabel("Percentage of outgoing edges (%)")
    plt.title("Distribution of Edge Types")
    plt.ylim(0, 100)

    for bar, edge in zip(bars, edges):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{percentages[edge]:.1f}% ({counts[edge]:,})",
            ha="center", va="bottom"
        )

    plt.tight_layout()
    plt.show()


def plot_degree_distribution(network):
    in_degrees = [degree for _, degree in network.in_degree()]
    out_degrees = [degree for _, degree in network.out_degree()]

    plt.figure(figsize=(10, 5))

    plt.hist(in_degrees, bins=50, alpha=0.6, label="In-Degree")
    plt.hist(out_degrees, bins=50, alpha=0.6, label="Out-Degree")

    plt.xlabel("Degree")
    plt.ylabel("Number of Nodes")
    plt.title("Degree Distribution")
    plt.legend()
    plt.yscale("log")
    plt.xscale("log")
    plt.tight_layout()
    plt.show()


def plot_manual_subnetwork(network, top_n=40):
    # Keep only manually labeled nodes
    manual_nodes = [
        node for node, data in network.nodes(data=True)
        if data.get("manual_label") in ("Human", "Bot")
    ]

    manual_network = network.subgraph(manual_nodes).copy()

    # Find the largest connected component
    largest_component = max(
        nx.connected_components(manual_network.to_undirected()),
        key=len
    )
    manual_network = manual_network.subgraph(largest_component).copy()

    # Select the most connected nodes
    top_nodes = sorted(
        manual_network.nodes(),
        key=lambda node: manual_network.degree(node),
        reverse=True
    )[:top_n]

    subnetwork = manual_network.subgraph(top_nodes).copy()

    # Color nodes by manual label
    colors = [
        "tomato" if subnetwork.nodes[node]["manual_label"] == "Bot"
        else "skyblue"
        for node in subnetwork.nodes()
    ]

    print(f"Manually labeled nodes: {len(manual_nodes):,}")
    print(f"Largest component: {len(manual_network):,}")
    print(f"Displayed nodes: {len(subnetwork):,}")
    print(f"Displayed edges: {subnetwork.number_of_edges():,}")

    plt.figure(figsize=(12, 9))
    pos = nx.spring_layout(subnetwork, seed=42)

    nx.draw_networkx(
        subnetwork,
        pos,
        node_color=colors,
        node_size=150,
        with_labels=False,
        arrows=False,
        edge_color="gray",
        alpha=0.8
    )

    plt.title("Subnetwork of Manually Labeled Users")
    plt.show()

    return subnetwork
