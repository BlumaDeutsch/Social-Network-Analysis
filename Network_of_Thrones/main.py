import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt


def create_network_graph(data):
    network = nx.Graph()
    network.add_weighted_edges_from(
        data[["Source", "Target", "Weight"]].itertuples(index=False, name=None)
    )
    return network


def giant_component_size(network):
    return len(max(nx.connected_components(network), key=len))


def edge_removal(network, reverse=True):
    edges = sorted(
        network.edges(data=True),
        key=lambda x: x[2]["weight"],
        reverse=reverse
    )

    graph = network.copy()
    results = [(0, giant_component_size(graph))]

    for edge in edges:
        graph.remove_edge(edge[0], edge[1])
        results.append((len(results), giant_component_size(graph)))

    return results


def edge_removal_betweenness_order(network):
    betweenness = nx.edge_betweenness_centrality(network)

    edges = sorted(
        betweenness.items(),
        key=lambda x: x[1],
        reverse=True
    )
    graph = network.copy()
    results = [(0, giant_component_size(graph))]

    for edge, _ in edges:
        graph.remove_edge(edge[0], edge[1])
        results.append((len(results), giant_component_size(graph)))

    return results


def plot_edge_removal(results_strong, results_weak, results_betweenness):
    plt.figure(figsize=(10, 6))

    plt.plot(
        [x[0] for x in results_strong],
        [x[1] for x in results_strong],
        label="Strong to Weak",
        color="red"
    )

    plt.plot(
        [x[0] for x in results_weak],
        [x[1] for x in results_weak],
        label="Weak to Strong",
        color="blue"
    )

    plt.plot(
        [x[0] for x in results_betweenness],
        [x[1] for x in results_betweenness],
        label="Betweenness Order",
        color="green"
    )

    plt.xlabel("Number of edges removed")
    plt.ylabel("Giant Component Size")
    plt.title("Edge Removal and Giant Component Size")
    plt.legend()
    plt.grid(True)
    plt.show()


def calculate_neighborhood_overlap(network):
    results = []

    for u, v, data in network.edges(data=True):
        neighbors_u = set(network.neighbors(u)) - {v}
        neighbors_v = set(network.neighbors(v)) - {u}

        common = neighbors_u & neighbors_v
        union = neighbors_u | neighbors_v

        overlap = len(common) / len(union) if union else 0

        results.append((data["weight"], overlap))

    return results


def plot_neighborhood_overlap(results):
    weights = [x[0] for x in results]
    overlaps = [x[1] for x in results]

    plt.figure(figsize=(10, 6))
    plt.scatter(weights, overlaps, alpha=0.6)

    plt.xlabel("Edge Weight")
    plt.ylabel("Neighborhood Overlap")
    plt.title("Neighborhood Overlap as Function of Weight")
    plt.grid(True)
    plt.show()


def generate_edge_removal_and_giant_component_size_plot(network):
    results_strong = edge_removal(network, reverse=True)
    results_weak = edge_removal(network, reverse=False)
    results_betweenness = edge_removal_betweenness_order(network)

    plot_edge_removal(
        results_strong,
        results_weak,
        results_betweenness
    )


def generate_neighborhood_overlap_plot(network):
    results = calculate_neighborhood_overlap(network)
    plot_neighborhood_overlap(results)


def main():
    data = pd.read_csv("./stormofswords.csv")
    network = create_network_graph(data)
    generate_edge_removal_and_giant_component_size_plot(network)
    generate_neighborhood_overlap_plot(network)


main()
