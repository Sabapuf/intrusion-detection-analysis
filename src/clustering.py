import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def find_optimal_clusters(X, max_k=10):
    """
    Определение оптимального числа кластеров методом локтя и силуэта
    """
    print("\n🎯 ОПРЕДЕЛЕНИЕ ОПТИМАЛЬНОГО ЧИСЛА КЛАСТЕРОВ")
    print("=" * 50)

    wcss = []  # Within-Cluster Sum of Square
    silhouette_scores = []

    print("🔍 Расчет метрик для разных чисел кластеров...")
    for k in range(2, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X, kmeans.labels_))
        print(f"   - k={k}: WCSS={wcss[-1]:.2f}, Silhouette={silhouette_scores[-1]:.4f}")

    # Визуализация
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Метод локтя
    ax1.plot(range(2, max_k + 1), wcss, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Количество кластеров', fontsize=12)
    ax1.set_ylabel('WCSS', fontsize=12)
    ax1.set_title('📐 Метод локтя', fontsize=14)
    ax1.grid(True, alpha=0.3)

    # Метод силуэта
    ax2.plot(range(2, max_k + 1), silhouette_scores, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('Количество кластеров', fontsize=12)
    ax2.set_ylabel('Silhouette Score', fontsize=12)
    ax2.set_title('📊 Метод силуэта', fontsize=14)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/plots/optimal_clusters.png', dpi=300, bbox_inches='tight')
    plt.show()

    optimal_k = np.argmax(silhouette_scores) + 2
    best_silhouette = silhouette_scores[optimal_k - 2]

    print(f"\n✅ Оптимальное число кластеров: {optimal_k}")
    print(f"📈 Лучший Silhouette Score: {best_silhouette:.4f}")

    return optimal_k, wcss, silhouette_scores


def perform_kmeans_clustering(X, n_clusters):
    """
    Выполнение K-means кластеризации
    """
    print("\n🔮 K-MEANS КЛАСТЕРИЗАЦИЯ")
    print("=" * 50)

    print(f"🚀 Запуск K-means с {n_clusters} кластерами...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)

    # Оценка качества кластеризации
    silhouette = silhouette_score(X, labels)

    print(f"📊 Результаты кластеризации:")
    print(f"   - Silhouette Score: {silhouette:.4f}")
    print(f"   - Размеры кластеров:")
    unique, counts = np.unique(labels, return_counts=True)
    for cluster, count in zip(unique, counts):
        print(f"     Кластер {cluster}: {count} записей ({count / len(labels) * 100:.1f}%)")

    return labels, kmeans, silhouette