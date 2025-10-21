import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score


def find_optimal_clusters(X, max_k=8):
    """
    Улучшенное определение оптимального числа кластеров
    """
    print("\n🎯 ОПРЕДЕЛЕНИЕ ОПТИМАЛЬНОГО ЧИСЛА КЛАСТЕРОВ")
    print("=" * 50)

    if len(X) < 100:
        print("⚠ Мало данных для анализа кластеров, используем k=2")
        return 2, [], []

    wcss = []  # Within-Cluster Sum of Square
    silhouette_scores = []
    calinski_scores = []

    print("🔍 Расчет метрик для разных чисел кластеров...")
    for k in range(2, max_k + 1):
        try:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X)
            labels = kmeans.labels_

            wcss.append(kmeans.inertia_)
            if len(np.unique(labels)) > 1:  # Проверяем, что есть хотя бы 2 кластера
                silhouette_scores.append(silhouette_score(X, labels))
                calinski_scores.append(calinski_harabasz_score(X, labels))
            else:
                silhouette_scores.append(0)
                calinski_scores.append(0)

            print(
                f"   - k={k}: WCSS={wcss[-1]:.2f}, Silhouette={silhouette_scores[-1]:.4f}, Calinski={calinski_scores[-1]:.2f}")
        except Exception as e:
            print(f"   - k={k}: Ошибка - {e}")
            wcss.append(0)
            silhouette_scores.append(0)
            calinski_scores.append(0)

    # Комплексная оценка оптимального k
    if silhouette_scores and any(s > 0 for s in silhouette_scores):
        # Нормализуем scores для комбинированной оценки
        sil_norm = np.array(silhouette_scores)
        cal_norm = np.array(calinski_scores)

        # Заменяем нули минимальными значениями
        sil_norm[sil_norm == 0] = np.min(sil_norm[sil_norm > 0]) if any(sil_norm > 0) else 0.1
        cal_norm[cal_norm == 0] = np.min(cal_norm[cal_norm > 0]) if any(cal_norm > 0) else 0.1

        # Нормализация
        sil_norm = (sil_norm - np.min(sil_norm)) / (np.max(sil_norm) - np.min(sil_norm))
        cal_norm = (cal_norm - np.min(cal_norm)) / (np.max(cal_norm) - np.min(cal_norm))

        combined_scores = 0.6 * sil_norm + 0.4 * cal_norm
        optimal_k = np.argmax(combined_scores) + 2
        best_score = combined_scores[optimal_k - 2]
    else:
        optimal_k = 2
        best_score = 0

    # Визуализация
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

    # Метод локтя
    ax1.plot(range(2, max_k + 1), wcss, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Количество кластеров')
    ax1.set_ylabel('WCSS')
    ax1.set_title('Метод локтя')
    ax1.grid(True, alpha=0.3)

    # Метод силуэта
    ax2.plot(range(2, max_k + 1), silhouette_scores, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('Количество кластеров')
    ax2.set_ylabel('Silhouette Score')
    ax2.set_title('Метод силуэта')
    ax2.grid(True, alpha=0.3)

    # Метод Calinski-Harabasz
    ax3.plot(range(2, max_k + 1), calinski_scores, 'go-', linewidth=2, markersize=8)
    ax3.set_xlabel('Количество кластеров')
    ax3.set_ylabel('Calinski-Harabasz Score')
    ax3.set_title('Метод Calinski-Harabasz')
    ax3.grid(True, alpha=0.3)

    # Комбинированная оценка
    ax4.plot(range(2, max_k + 1), combined_scores, 'mo-', linewidth=2, markersize=8)
    ax4.set_xlabel('Количество кластеров')
    ax4.set_ylabel('Combined Score')
    ax4.set_title('Комбинированная оценка')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/plots/optimal_clusters.png', dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\n✅ Оптимальное число кластеров: {optimal_k}")
    print(f"📈 Лучший комбинированный score: {best_score:.4f}")

    return optimal_k, wcss, silhouette_scores


def perform_kmeans_clustering(X, n_clusters):
    """
    Улучшенная K-means кластеризация с дополнительными метриками
    """
    print("\n🔮 K-MEANS КЛАСТЕРИЗАЦИЯ")
    print("=" * 50)

    print(f"🚀 Запуск K-means с {n_clusters} кластерами...")

    # Используем улучшенную инициализацию
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=20,  # Увеличиваем количество инициализаций
        init='k-means++',  # Улучшенная инициализация
        max_iter=300,
        tol=1e-4
    )

    labels = kmeans.fit_predict(X)

    # Расширенная оценка качества кластеризации
    silhouette = silhouette_score(X, labels)
    calinski = calinski_harabasz_score(X, labels)
    davies_bouldin = davies_bouldin_score(X, labels)

    print(f"📊 Результаты кластеризации:")
    print(f"   - Silhouette Score: {silhouette:.4f}")
    print(f"   - Calinski-Harabasz Score: {calinski:.2f}")
    print(f"   - Davies-Bouldin Score: {davies_bouldin:.4f}")

    print(f"   - Размеры кластеров:")
    unique, counts = np.unique(labels, return_counts=True)
    for cluster, count in zip(unique, counts):
        percentage = count / len(labels) * 100
        print(f"     Кластер {cluster}: {count} записей ({percentage:.1f}%)")

    # Анализ компактности кластеров
    cluster_compactness = []
    for i in range(n_clusters):
        cluster_points = X[labels == i]
        if len(cluster_points) > 1:
            centroid = kmeans.cluster_centers_[i]
            distances = np.linalg.norm(cluster_points - centroid, axis=1)
            compactness = np.mean(distances)
            cluster_compactness.append(compactness)
            print(f"     Кластер {i} компактность: {compactness:.4f}")

    return labels, kmeans, silhouette