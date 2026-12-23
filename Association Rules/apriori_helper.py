import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

def draw_plot(support, confidence, lift):
    plt.figure(figsize=(12, 8))
    points = plt.scatter(support, confidence, alpha=0.8, s=100, c=lift, cmap="RdBu", edgecolors="black")
    plt.colorbar(points).set_label("Lift")
    plt.title(f"{len(support)} association rules")
    plt.xlabel("Support")
    plt.ylabel("Confidence")
    plt.show()

def draw_graph(rules, rules_to_show, metric=None):
    if metric not in {None, "lift", "conviction", "confidence", "support"}:
        raise ValueError("Unknown rule metric")
    if not isinstance(rules_to_show, int) or rules_to_show < 0:
        raise ValueError("rules_to_show must be a nonnegative integer")
    selected = rules.head(rules_to_show)
    graph = nx.DiGraph()
    for _, row in selected.iterrows():
        weight = float(row[metric]) if metric else 2.0
        weight = float(np.clip(weight, 0.1, 10)) if np.isfinite(weight) else 10.0
        for antecedent in row['antecedents']:
            for consequent in row['consequents']:
                graph.add_edge(antecedent, consequent, weight=weight)
    plt.figure(figsize=(12, 8))
    if graph.number_of_nodes():
        nx.draw(graph, nx.spring_layout(graph, seed=42), with_labels=True,
                node_color='turquoise', width=[edge[2]['weight'] for edge in graph.edges(data=True)])
    plt.title(f"Association rules: {len(selected)} selected")
    plt.show()
