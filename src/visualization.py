import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

# Настройки стиля
plt.style.use('seaborn-v0_8')
FIGURE_SIZE = (12, 8)


def visualize_clustering_results(X, labels, method_name):
    """
    Визуализация результатов кластеризации с помощью PCA
    """
    print("\n🎨 ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ КЛАСТЕРИЗАЦИИ")
    print("=" * 50)

    # Применение PCA для визуализации в 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    explained_variance = pca.explained_variance_ratio_
    total_variance = sum(explained_variance)

    print(f"📊 Анализ главных компонент (PCA):")
    print(f"   - PC1: {explained_variance[0]:.4f} ({explained_variance[0] * 100:.1f}%)")
    print(f"   - PC2: {explained_variance[1]:.4f} ({explained_variance[1] * 100:.1f}%)")
    print(f"   - Суммарная объясненная дисперсия: {total_variance:.4f} ({total_variance * 100:.1f}%)")

    # Визуализация кластеров
    plt.figure(figsize=FIGURE_SIZE)

    # Создание scatter plot с цветами по кластерам
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1],
                          c=labels, cmap='viridis', alpha=0.7, s=30,
                          edgecolors='white', linewidth=0.5)

    plt.colorbar(scatter, label='Кластер')
    plt.xlabel(f'PC1 ({explained_variance[0] * 100:.1f}% дисперсии)')
    plt.ylabel(f'PC2 ({explained_variance[1] * 100:.1f}% дисперсии)')
    plt.title(f'K-means кластеризация: {method_name}')
    plt.grid(True, alpha=0.3)

    # Добавление информации о кластерами
    unique_labels = np.unique(labels)
    plt.text(0.02, 0.98, f'Кластеры: {len(unique_labels)}',
             transform=plt.gca().transAxes, fontsize=11,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig('results/plots/kmeans_clustering.png', dpi=300, bbox_inches='tight')
    plt.show()


def analyze_cluster_characteristics(df, labels, numeric_columns):
    """
    Анализ характеристик и состава кластеров
    """
    print("\n🔍 АНАЛИЗ ХАРАКТЕРИСТИК КЛАСТЕРОВ")
    print("=" * 50)

    df_analysis = df.copy()
    df_analysis['cluster'] = labels

    # Анализ средних значений по кластерам
    cluster_means = df_analysis.groupby('cluster')[numeric_columns].mean()

    print("📊 Средние значения признаков по кластерам:")
    print(cluster_means.round(4))

    # Анализ распределения Scan_Type по кластерам
    if 'Scan_Type' in df_analysis.columns:
        cross_tab = pd.crosstab(df_analysis['cluster'], df_analysis['Scan_Type'])

        print("\n🎯 Распределение типов трафика по кластерам:")
        print(cross_tab)

        # Нормализованная визуализация
        cross_tab_normalized = cross_tab.div(cross_tab.sum(axis=1), axis=0)

        plt.figure(figsize=FIGURE_SIZE)
        ax = cross_tab_normalized.plot(kind='bar', stacked=True, ax=plt.gca(),
                                       color=['#2ecc71', '#e74c3c', '#3498db'])

        plt.title('Распределение Scan_Type по кластерам')
        plt.xlabel('Кластер')
        plt.ylabel('Доля')
        plt.legend(title='Тип трафика', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=0)

        # Добавление процентных значений на столбцы
        for container in ax.containers:
            ax.bar_label(container, fmt='%.2f', label_type='center', fontsize=9,
                         color='white', fontweight='bold')

        plt.tight_layout()
        plt.savefig('results/plots/cluster_scan_type_distribution.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    return cluster_means, cross_tab


def plot_neural_network_results(autoencoder, neural_network=None):
    """
    Визуализация результатов нейронных сетей
    """
    print("\n📈 ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ НЕЙРОННЫХ СЕТЕЙ")
    print("=" * 50)

    # Визуализация обучения автокодировщика
    if autoencoder:
        autoencoder.plot_training_history()

    # Визуализация обучения нейронной сети (если есть)
    if neural_network:
        neural_network.plot_training_history()


def create_summary_report(metrics, optimal_k, df, silhouette_score):
    """
    Создание итогового отчета с выводами
    """
    print("\n" + "=" * 80)
    print("📋 ИТОГОВЫЙ ОТЧЕТ")
    print("=" * 80)

    # Раздел 1: Данные
    print(f"\n📊 1. АНАЛИЗ ДАННЫХ:")
    print(f"   • Объем данных: {df.shape[0]:,} записей, {df.shape[1]} признаков")

    if 'Scan_Type' in df.columns:
        scan_dist = df['Scan_Type'].value_counts()
        print(f"   • Распределение типов трафика:")
        for scan_type, count in scan_dist.items():
            percentage = (count / len(df)) * 100
            print(f"     - {scan_type}: {count:,} ({percentage:.1f}%)")

    # Раздел 2: Кластеризация
    print(f"\n🔮 2. РЕЗУЛЬТАТЫ K-MEANS КЛАСТЕРИЗАЦИИ:")
    print(f"   • Оптимальное число кластеров: {optimal_k}")
    print(f"   • Silhouette Score: {silhouette_score:.4f}")

    # Интерпретация Silhouette Score
    if silhouette_score > 0.7:
        silhouette_interpretation = "отличное разделение"
    elif silhouette_score > 0.5:
        silhouette_interpretation = "разумное разделение"
    elif silhouette_score > 0.25:
        silhouette_interpretation = "слабое разделение"
    else:
        silhouette_interpretation = "нет существенной структуры"

    print(f"   • Интерпретация: {silhouette_interpretation}")

    # Раздел 3: Качество классификации
    if metrics and 'auc' in metrics:
        print(f"\n🎯 3. КАЧЕСТВО БИНАРНОЙ КЛАССИФИКАЦИИ:")
        print(f"   • AUC: {metrics.get('auc', 0):.4f}")
        print(f"   • Accuracy: {metrics.get('accuracy', 0):.4f}")
        print(f"   • Precision: {metrics.get('precision', 0):.4f}")
        print(f"   • Recall: {metrics.get('recall', 0):.4f}")
        print(f"   • F1-Score: {metrics.get('f1_score', 0):.4f}")

    # Раздел 4: Выводы и рекомендации
    print(f"\n💡 4. ВЫВОДЫ И РЕКОМЕНДАЦИИ:")

    if metrics and metrics.get('auc', 0) > 0.8:
        print("   ✅ Качество кластеризации ВЫСОКОЕ")
        print("   ✅ K-means эффективно разделяет нормальный трафик и атаки")
        print("   ✅ Модель пригодна для практического применения")
    elif metrics and metrics.get('auc', 0) > 0.6:
        print("   ⚠ Качество кластеризации СРЕДНЕЕ")
        print("   ⚠ Рекомендуется дополнительная обработка признаков")
        print("   ⚠ Рассмотреть другие методы предобработки данных")
    else:
        print("   ❌ Качество кластеризации НИЗКОЕ")
        print("   ❌ Рекомендуется:")
        print("      - Анализ и отбор признаков")
        print("      - Использование других алгоритмов")
        print("      - Увеличение объема данных")

    print(f"\n📁 Результаты сохранены в папке 'results/'")
    print("🎨 Построены графики:")
    print("   - optimal_clusters.png (метод локтя и силуэта)")
    print("   - kmeans_clustering.png (визуализация кластеров)")
    print("   - cluster_scan_type_distribution.png (распределение по кластерам)")
    if metrics and 'auc' in metrics:
        print("   - roc_cm_k-means.png (ROC-кривая и матрица ошибок)")