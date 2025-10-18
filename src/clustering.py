import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt
from config.params import CLUSTERING_METRICS, MAX_CLUSTERS


class CustomKMeans:
    """Кастомная реализация K-means с различными метриками расстояния"""

    def __init__(self, n_clusters=3, max_iters=100, distance_metric='euclidean', random_state=42):
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.distance_metric = distance_metric
        self.random_state = random_state

    def _calculate_distance(self, X, centers):
        if self.distance_metric == 'euclidean':
            return cdist(X, centers, metric='euclidean')
        elif self.distance_metric == 'manhattan':
            return cdist(X, centers, metric='cityblock')
        elif self.distance_metric == 'chebyshev':
            return cdist(X, centers, metric='chebyshev')

    def fit(self, X):
        # Инициализация центроидов
        np.random.seed(self.random_state)
        random_indices = np.random.permutation(X.shape[0])[:self.n_clusters]
        self.centroids = X[random_indices]

        for i in range(self.max_iters):
            # Расчет расстояний
            distances = self._calculate_distance(X, self.centroids)

            # Назначение кластеров
            self.labels_ = np.argmin(distances, axis=1)

            # Обновление центроидов
            new_centroids = np.array([X[self.labels_ == j].mean(axis=0)
                                      for j in range(self.n_clusters)])

            # Проверка сходимости
            if np.allclose(self.centroids, new_centroids):
                break

            self.centroids = new_centroids

        return self


def find_optimal_clusters(X, max_k=MAX_CLUSTERS):
    """Функция для определения оптимального числа кластеров"""
    print("Определение оптимального числа кластеров...")

    wcss = []  # Within-Cluster Sum of Square
    silhouette_scores = []

    for k in range(2, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X, kmeans.labels_))

    # Визуализация
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Метод локтя
    ax1.plot(range(2, max_k + 1), wcss, 'bo-')
    ax1.set_xlabel('Количество кластеров')
    ax1.set_ylabel('WCSS')
    ax1.set_title('Метод локтя')
    ax1.grid(True)

    # Метод силуэта
    ax2.plot(range(2, max_k + 1), silhouette_scores, 'ro-')
    ax2.set_xlabel('Количество кластеров')
    ax2.set_ylabel('Silhouette Score')
    ax2.set_title('Метод силуэта')
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('results/plots/optimal_clusters.png', dpi=300, bbox_inches='tight')
    plt.show()

    optimal_k = np.argmax(silhouette_scores) + 2
    print(f"Оптимальное число кластеров: {optimal_k}")

    return optimal_k, wcss, silhouette_scores


def perform_kmeans_clustering(X, n_clusters, metrics=CLUSTERING_METRICS):
    """Выполнение K-means кластеризации с различными метриками"""
    print("\n" + "=" * 50)
    print("K-MEANS КЛАСТЕРИЗАЦИЯ")
    print("=" * 50)

    results = {}

    for metric in metrics:
        print(f"K-means с метрикой {metric}...")
        kmeans = CustomKMeans(n_clusters=n_clusters, distance_metric=metric)
        kmeans.fit(X)
        results[metric] = kmeans.labels_
        score = silhouette_score(X, kmeans.labels_)
        print(f"  Silhouette Score = {score:.4f}")

    return results


def perform_kmeans_plus_plus(X, n_clusters, metrics=CLUSTERING_METRICS):
    """Выполнение K-means++ кластеризации"""
    print("\n" + "=" * 50)
    print("K-MEANS++ КЛАСТЕРИЗАЦИЯ")
    print("=" * 50)

    results = {}

    for metric in metrics:
        print(f"K-means++ с метрикой {metric}...")
        # Используем стандартную реализацию scikit-learn
        kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X)
        results[metric] = kmeans.labels_
        score = silhouette_score(X, kmeans.labels_)
        print(f"  Silhouette Score = {score:.4f}")

    return results


def perform_agglomerative_clustering(X, n_clusters, metrics=CLUSTERING_METRICS):
    """Выполнение агломеративной кластеризации"""
    print("\n" + "=" * 50)
    print("АГЛОМЕРАТИВНАЯ КЛАСТЕРИЗАЦИЯ")
    print("=" * 50)

    results = {}

    for metric in metrics:
        print(f"Агломеративная кластеризация с метрикой {metric}...")

        # Выбор linkage в зависимости от метрики
        if metric == 'euclidean':
            linkage_method = 'ward'
        else:
            linkage_method = 'complete'

        agg = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
        labels = agg.fit_predict(X)
        results[metric] = labels
        score = silhouette_score(X, labels)
        print(f"  Silhouette Score = {score:.4f}")

    return results


def create_dendrogram(X, method='ward', max_samples=1000):
    """Создание дендрограммы для агломеративной кластеризации"""
    print("Создание дендрограммы...")

    # Берем подвыборку для визуализации
    if len(X) > max_samples:
        indices = np.random.choice(len(X), max_samples, replace=False)
        X_sample = X[indices]
    else:
        X_sample = X

    plt.figure(figsize=(12, 8))
    Z = linkage(X_sample, method=method)
    dendrogram(Z)
    plt.title('Дендрограмма агломеративной кластеризации')
    plt.xlabel('Индексы образцов')
    plt.ylabel('Расстояние')
    plt.grid(True, alpha=0.3)
    plt.savefig('results/plots/dendrogram.png', dpi=300, bbox_inches='tight')
    plt.show()