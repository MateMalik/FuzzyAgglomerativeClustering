from sklearn.preprocessing import StandardScaler
from METRICS import *
import pickle




def LoadData(file):
    path = 'DATASETS/'
    data = pd.read_csv(path + file)
    return data


def fuzzy_agglomerative(data, alpha=0.7, p=0.5, tnorm_name="product"):
    tnorm = TNORMS[tnorm_name]

    clusters = [{i} for i in range(len(data))]
    history = []
    print('fuzzy agglomerative')
    while True:
        best_sim = -1
        best_pair = None

        # External similarity for merge selection
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                sim = cluster_similarity_external(clusters[i], clusters[j], data, tnorm, p)
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (i, j)
        if best_sim < alpha:
            break

        i, j = best_pair
        new_cluster = clusters[i] | clusters[j]
        # Internal similarity of the merged cluster
        internal_sim = cluster_similarity_internal(new_cluster, data, tnorm, p)


        history.append((clusters[i], clusters[j], best_sim, internal_sim))

        print(f'{tnorm_name} | Number of clusters: {len(clusters) - 1} | External sim: {best_sim:.4f} | Internal sim: {internal_sim:.4f}')

        clusters.pop(j)
        clusters.pop(i)
        clusters.append(new_cluster)
    return clusters, history

def run_all_tnorms(data, alpha=0.7, p=1.0):
    histories = {}
    all_clusters = {}
    linkages = {}
    for name in ["product", "godel", "lukasiewicz", "hamacher"]:
        clusters, history = fuzzy_agglomerative(
            data=data,
            alpha=alpha,
            p=p,
            tnorm_name=name
        )

        Z = build_fuzzy_linkage(history, len(data))
        linkages[name] = Z
        histories[name] = history
        all_clusters[name] = clusters
    return all_clusters, histories

def build_fuzzy_linkage(history, n_samples):
    """
    Build a valid SciPy linkage matrix from fuzzy merge history.
    Height = 1 - similarity.
    """

    Z = []
    current_cluster_id = n_samples

    # Each cluster starts as its own ID
    cluster_id_map = {i: i for i in range(n_samples)}

    for Ci, Cj, sim, _ in history:

        # Get current cluster IDs (not observation IDs!)
        id_i = cluster_id_map[next(iter(Ci))]
        id_j = cluster_id_map[next(iter(Cj))]

        # Height = 1 - similarity (convert similarity → distance)
        height = 1.0 - sim
        size = len(Ci) + len(Cj)

        # Append valid linkage row
        Z.append([id_i, id_j, height, size])

        # Assign new cluster ID to all members of merged cluster
        for idx in (Ci | Cj):
            cluster_id_map[idx] = current_cluster_id

        current_cluster_id += 1

    return np.array(Z)

def ClustersPlot(data, all_clusters):

    fig, ax = plt.subplots(2, 2, figsize=(16, 10))

    names = ["product", "godel", "lukasiewicz", "hamacher"]
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]

    for name, pos in zip(names, positions):
        # Assign labels
        clusters = all_clusters[name]

        labels = clusters_to_labels(clusters, len(data))

        a = ax[pos]
        a.scatter(data[:, 0], data[:, 1], c=labels, cmap='tab10', s=50)
        a.set_title(f"{name.capitalize()} T-norm, \n Number of clusters: {len(clusters)}")
        a.set_xlabel("Annual Income")
        a.set_ylabel("Spending Score")
        a.grid(True)

    plt.tight_layout()
    plt.show()


def plot_tnorm_comparison_single_with_classical(histories, classical_sim, alpha):
    fig, ax = plt.subplots(figsize=(16, 10))

    colors = {
        "product": "blue",
        "godel": "green",
        "lukasiewicz": "red",
        "hamacher": "orange",
        "classical": "purple"
    }

    # Plot fuzzy t-norm dendrograms
    for name, history in histories.items():
        ext = [h[2] for h in history]  # external similarity
        steps = np.arange(len(ext))

        ax.plot(
            steps,
            ext,
            marker='o',
            linewidth=1,
            markersize=6,
            label=f"{name.capitalize()} t-norm",
            color=colors[name]
        )

    # Plot classical dendrogram similarity curve
    classical_steps = np.arange(len(classical_sim))
    ax.plot(
        classical_steps,
        classical_sim,
        marker='x',
        linestyle='--',
        linewidth=2,
        label="Classical Ward linkage",
        color=colors["classical"]
    )

    # α-cut threshold line
    ax.axhline(
        y=alpha,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"α-cut = {alpha}"
    )

    # Display α-cut value next to the line
    ax.text(
        x=-9,  # right side of the plot
        y=alpha - 0.05,  # slightly above the line
        s=f"α = {alpha}",
        fontsize=10,
        fontweight="bold",
        color="black"
    )

    ax.set_title("Unified Comparison: Fuzzy T-norms vs Classical Agglomerative")
    ax.set_xlabel("Merge step")
    ax.set_ylabel("Similarity")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    plt.show()

def classical_agglomerative_similarity(data):
    Z = linkage(data, method='ward')
    distances = Z[:, 2]          # merge heights
    similarities = 1 / (1 + distances)
    return similarities


def generate_simulation_data(X, seed=None):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(X), len(X))  # bootstrap
    return X[idx]

def run_simulations(X, n_sims=100, alpha=0.7, p=1.0):
    all_rows = []
    for s in range(n_sims):
        print(f"--------------- Running simulation: {s} ---------------")
        X_sim = generate_simulation_data(X, seed=s)
        all_clusters, histories = run_all_tnorms(X_sim, alpha=alpha, p=p)
        _, sim_results = compute_all_metrics(X_scaled, all_clusters, histories, alpha)
        for row in sim_results:
            row["Simulation"] = s
            all_rows.append(row)
    return pd.DataFrame(all_rows)

if __name__ == '__main__':
    alpha = 0.27
    p = 1.0

    file = 'MallCustomers'
    dataset = LoadData(f"{file}.csv")

    if file == 'MallCustomers':
        X = dataset.iloc[:, [3, 4]].values  # Annual Income, Spending Score
    elif file == 'Iris':
        X = dataset.iloc[:, [1, 2, 3, 4]].values
    elif file == 'Apples':
        dataset_df = pd.DataFrame(dataset)
        dataset_df["Acidity"] = pd.to_numeric(dataset_df["Acidity"], errors="coerce")
        dataset_df.dropna(axis=0, how='any', inplace=True)
        X = dataset_df.iloc[:, [1, 2, 3, 4, 5, 6, 7]].values
        # print(X)
    scaler = StandardScaler()
    """transform data"""
    X_scaled = scaler.fit_transform(X)

    try:
        all_clusters = pickle.load(open(f"{file}_all_clusters_027.sav", "rb"))
        histories = pickle.load(open(f"{file}_histories_027.sav", "rb"))
    except:
        all_clusters, histories = run_all_tnorms(X_scaled, alpha=alpha, p=p)

        pickle.dump(all_clusters, open(f"{file}_all_clusters_027.sav", "wb"))
        pickle.dump(histories, open(f"{file}_histories_027.sav", "wb"))

    # 2. Compute classical similarity curve
    classical_sim = classical_agglomerative_similarity(X_scaled)

    # 3. Visualize all dendrograms
    plot_tnorm_comparison_single_with_classical(histories, classical_sim, alpha=alpha)

    # 4. Visualize clustering result
    ClustersPlot(X_scaled, all_clusters)

    # 5. Metrics analyse
    results, _ = compute_all_metrics(X_scaled, all_clusters, histories, alpha)
    print_metrics_table(results)

    areas = compute_radar_area(results)
    plot_radar_and_area_bar(results, areas)

    # 6. Simulations
    df = run_simulations(X_scaled, n_sims=100, alpha=alpha, p=p)
    df.to_excel('simulations_result.xlsx')
    print(df)
    summary = df.groupby("Method").agg({
        "Silhouette": ["mean", "std"],
        "CH": ["mean", "std"],
        "DB": ["mean", "std"],
        "Dunn": ["mean", "std"],
        "Xie-Beni": ["mean", "std"],
    })
    summary.to_excel('simulations_summary.xlsx')
    #
    print(summary)