import pandas as pd
from pathlib import Path
import json
from functions import *
from graph_functions import *


accounts, labels, edges, user_posts = get_data()
information_structure = get_information_structure()
print(json.dumps(information_structure, indent=4))

network = create_network_graph(edges)
# show_network_graph(network)

largest_network = find_largest_connected_component(network)

print("Nodes:", largest_network.number_of_nodes())
print("Edges:", largest_network.number_of_edges())

labeled_network = add_user_labels(largest_network, accounts, labels)
manual_subnetwork = plot_manual_subnetwork(labeled_network)
print("----\n", nx.number_weakly_connected_components(network))
analyze_user_labels(labeled_network)


counts, percentages = calculate_edge_types(labeled_network, "manual_label")
print("Edge Type Counts:")
for edge_type, count in counts.items():
    print(f"{edge_type}: {count}")

print("\nEdge Type Percentages:")
for edge_type, percentage in percentages.items():
    print(f"{edge_type}: {percentage:.2f}%")

plot_edge_types(counts, percentages)

# sigma = check_small_world(labeled_network)

# centrality_results = compare_centrality(labeled_network)

plot_degree_distribution(labeled_network)