import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy.cluster.hierarchy import linkage



def tnorm_product(vals):
    return np.prod(vals)

def tnorm_godel(vals):
    return np.min(vals)

def tnorm_lukasiewicz(vals):
    # Lukasiewicz folding: T(a1,...,an) = max(0, sum(vals) - (n-1))
    return max(0.0, np.sum(vals) - (len(vals) - 1))

def tnorm_hamacher(vals):
    # Fold pairwise: T(a,b) = ab / (a + b - ab)
    result = vals[0]
    for v in vals[1:]:
        denom = result + v - result * v
        result = (result * v) / denom if denom != 0 else 0
    return result


TNORMS = {
    "product": tnorm_product,
    "godel": tnorm_godel,
    "lukasiewicz": tnorm_lukasiewicz,
    "hamacher": tnorm_hamacher
}


def fuzzy_equivalence(x, y, p=0.5):
    d = np.linalg.norm(x - y)
    return 1/(1 + p * d)


def cluster_similarity_external(Ci, Cj, data, tnorm, p=0.5):
    vals = []
    for i in Ci:
        for j in Cj:
            vals.append(fuzzy_equivalence(data[i], data[j], p))
    return tnorm(vals)


def cluster_similarity_internal(C, data, tnorm, p=0.5):
    vals = []
    C_list = list(C)
    for i in range(len(C_list)):
        for j in range(i + 1, len(C_list)):
            vals.append(fuzzy_equivalence(data[C_list[i]], data[C_list[j]], p))

    if len(vals) == 0:
        return 1.0  # singleton cluster = maximal cohesion

    return tnorm(vals)

def plot_radar_and_area_bar(results, areas):
    """
    Display radar plot and radar area bar chart in the same figure (two axes).
    Legend is placed in the upper-right corner of the radar plot.
    """

    df = pd.DataFrame(results, columns=[
        "Method", "Silhouette", "CH", "DB", "Dunn", "Xie-Beni"
    ])

    metrics = ["Silhouette", "CH", "DB", "Dunn", "Xie-Beni"]

    # Prepare data
    methods = df["Method"].values
    values = df[metrics].copy()

    # Invert metrics where lower = better
    values["DB"] = 1 / values["DB"].replace(0, np.nan)
    values["Xie-Beni"] = 1 / values["Xie-Beni"].replace(0, np.nan)

    # Replace Inf with NaN
    values = values.replace([np.inf, -np.inf], np.nan)

    # Fill NaN with column minimum
    values = values.fillna(0)

    # Normalize each metric to [0,1]
    norm_values = (values - values.min()) / (values.max() - values.min()).replace(0, 1)

    # Radar geometry
    num_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False).tolist()
    angles += angles[:1]

    # Colors
    colors = {
        "product": "blue",
        "godel": "green",
        "lukasiewicz": "red",
        "hamacher": "orange",
        "classical": "purple"
    }

    # Create unified figure
    fig = plt.figure(figsize=(18, 9))

    # -----------------------------
    # LEFT: RADAR PLOT
    # -----------------------------
    ax1 = plt.subplot(121, polar=True)

    for i, method in enumerate(methods):
        vals = norm_values.iloc[i].tolist()
        vals += vals[:1]

        color = colors.get(method.lower(), "black")

        ax1.plot(angles, vals, linewidth=2, label=method, color=color)
        ax1.fill(angles, vals, alpha=0.15, color=color)

        # Label near polygon
        ax1.text(
            angles[-2], vals[-2] + 0.05,
            method,
            fontsize=12,
            fontweight='bold',
            color=color
        )

    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(metrics, fontsize=16, color='red', fontweight='bold')
    ax1.set_title("Radar Plot: Clustering Quality Comparison", fontsize=18, fontweight="bold")

    # ⭐ Legend in upper-right corner
    ax1.legend(loc="upper right", bbox_to_anchor=(1.25, 1.0), fontsize=16)

    # -----------------------------
    # RIGHT: BAR CHART OF RADAR AREAS
    # -----------------------------
    ax2 = plt.subplot(122)

    method_list = list(areas.keys())
    area_values = list(areas.values())
    bar_colors = [colors.get(m.lower(), "gray") for m in method_list]

    bars = ax2.bar(method_list, area_values, color=bar_colors)

    # Add numeric labels
    for bar in bars:
        height = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.01,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontsize=14,
            fontweight="bold"
        )

    ax2.set_title("Radar Polygon Area Comparison", fontsize=18, fontweight='bold')
    ax2.set_ylabel("Radar Area (Normalized Metrics)", fontsize=16)
    ax2.set_xticklabels(labels=method_list, fontsize=16)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()


def compute_radar_area(results):
    """
    Compute the area of each radar polygon for all clustering methods.
    Handles NaN, Inf, None, and zero-division safely.
    """

    df = pd.DataFrame(results, columns=[
        "Method", "Silhouette", "CH", "DB", "Dunn", "Xie-Beni"
    ])

    metrics = ["Silhouette", "CH", "DB", "Dunn", "Xie-Beni"]

    # Extract only the metrics we need
    values = df[metrics].copy()

    # Replace None with NaN
    values = values.replace({None: np.nan})

    # Invert metrics where lower = better
    # Avoid division by zero
    values["DB"] = 1 / values["DB"].replace(0, np.nan)
    values["Xie-Beni"] = 1 / values["Xie-Beni"].replace(0, np.nan)

    # Replace Inf with NaN
    values = values.replace([np.inf, -np.inf], np.nan)

    # Fill NaN with column minimum (worst performance)
    values = values.fillna(0)
    print(values)
    # Normalize each metric to [0,1]
    # Avoid division by zero if max == min
    norm_values = (values - values.min()) / (values.max() - values.min()).replace(0, 1)
    print(norm_values)
    # Radar geometry
    num_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False)

    areas = {}

    for i, method in enumerate(df["Method"].values):
        r = norm_values.iloc[i].values  # radii
        theta = angles

        # Close polygon
        r_closed = np.append(r, r[0])
        theta_closed = np.append(theta, theta[0])

        # Convert polar → Cartesian
        x = r_closed * np.cos(theta_closed)
        y = r_closed * np.sin(theta_closed)

        # Shoelace formula
        area = 0.5 * np.abs(
            np.dot(x[:-1], y[1:]) - np.dot(y[:-1], x[1:])
        )

        areas[method] = area

    return areas

def compute_xie_beni_crisp(X, labels):
    clusters = [X[labels == k] for k in np.unique(labels)]
    centroids = [np.mean(c, axis=0) for c in clusters]

    # numerator: sum of squared distances to centroid
    num = 0
    for k, c in enumerate(clusters):
        num += np.sum(np.linalg.norm(c - centroids[k], axis=1)**2)

    # denominator: min centroid distance squared
    min_dist = np.inf
    for i in range(len(centroids)):
        for j in range(i+1, len(centroids)):
            d = np.linalg.norm(centroids[i] - centroids[j])**2
            min_dist = min(min_dist, d)

    return num / (len(X) * min_dist)

def compute_dunn_index(X, labels):
    clusters = [X[labels == k] for k in np.unique(labels)]
    # inter-cluster distance = min distance between cluster centroids
    centroids = [np.mean(c, axis=0) for c in clusters]
    inter = np.inf
    for i in range(len(centroids)):
        for j in range(i+1, len(centroids)):
            inter = min(inter, np.linalg.norm(centroids[i] - centroids[j]))
    # intra-cluster distance = max cluster diameter
    intra = 0
    for c in clusters:
        if len(c) > 1:
            d = np.max([np.linalg.norm(a - b) for a in c for b in c])
            intra = max(intra, d)
    return inter / intra if intra > 0 else 0

def compute_xie_beni(X, labels):
    clusters = [X[labels == k] for k in np.unique(labels)]
    centroids = [np.mean(c, axis=0) for c in clusters]
    # numerator: sum of squared distances to centroid
    num = 0
    for k, c in enumerate(clusters):
        num += np.sum(np.linalg.norm(c - centroids[k], axis=1)**2)
    # denominator: min centroid distance squared
    min_dist = np.inf
    for i in range(len(centroids)):
        for j in range(i+1, len(centroids)):
            d = np.linalg.norm(centroids[i] - centroids[j])**2
            min_dist = min(min_dist, d)
    return num / (len(X) * min_dist)


def compute_all_metrics(X, all_clusters, histories, alpha):
    results = []
    results_sim = []

    for name, history in histories.items():

        # final clusters
        clusters = all_clusters[name]
        labels = clusters_to_labels(clusters, len(X))

        # classical metrics
        sil = silhouette_score(X, labels)
        ch = calinski_harabasz_score(X, labels)
        db = davies_bouldin_score(X, labels)
        dunn = compute_dunn_index(X, labels)
        xb = compute_xie_beni(X, labels)

        results.append([name, sil, ch, db, dunn, xb])
        areas = compute_radar_area(results)

        results_sim.append({
            "Method": name,
            "Silhouette": sil,
            "CH": ch,
            "DB": db,
            "Dunn": dunn,
            "Xie-Beni": xb,
            "Radar Area": areas[name]
        })
    # classical Ward
    Z = linkage(X, method='ward')
    from scipy.cluster.hierarchy import fcluster
    classical_labels = fcluster(Z, t=alpha, criterion='distance')

    sil = silhouette_score(X, classical_labels)
    ch = calinski_harabasz_score(X, classical_labels)
    db = davies_bouldin_score(X, classical_labels)
    dunn = compute_dunn_index(X, classical_labels)
    xb = compute_xie_beni_crisp(X, classical_labels)  # <-- NEW

    results.append(["classical", sil, ch, db, dunn, xb])
    areas = compute_radar_area(results)
    results_sim.append({
        "Method": "classical",
        "Silhouette": sil,
        "CH": ch,
        "DB": db,
        "Dunn": dunn,
        "Xie-Beni": xb,
        "Radar Area": areas['classical']
    })
    return results, results_sim



def print_metrics_table(results):
    df = pd.DataFrame(results, columns=[
        "Method", "Silhouette", "CH", "DB", "Dunn", "Xie-Beni"
    ])
    print(df)

def clusters_to_labels(clusters, n_samples):
    labels = np.zeros(n_samples, dtype=int)
    for idx, C in enumerate(clusters):
        for i in C:
            labels[i] = idx
    return labels