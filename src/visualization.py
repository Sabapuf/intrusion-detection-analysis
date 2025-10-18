import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.decomposition import PCA
import pandas as pd
from config.params import FIGURE_SIZE, COLOR_PALETTE


def visualize_clustering_results(X, clustering_results, method_names):
    """Визуализация результатов кластеризации с помощью PCA"""
    print("Визуализация результатов кластеризации...")

    # Применение PCA для визуализации в 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    print(f"Объясненная дисперсия PCA: {pca.explained_variance_ratio_}")
    print(f"Суммарная объясненная дисперсия: {sum(pca.explained_variance_ratio_):.4f}")

    # Создание subplot для каждого метода
    n_methods = len(method_names)
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    axes = axes.ravel()

    plot_idx = 0
    for method_name in method_names:
        if method_name in clustering_results:
            for metric in ['euclidean', 'manhattan', 'chebyshev']:
                if metric in clustering_results[method_name]:
                    labels = clustering_results[method_name][metric]

                    scatter = axes[plot_idx].scatter(
                        X_pca[:, 0], X_pca[:, 1],
                        c=labels, cmap=COLOR_PALETTE, alpha=0.6, s=10
                    )
                    axes[plot_idx].set_title(f'{method_name}\n({metric})', fontsize=12)
                    axes[plot_idx].set_xlabel('PC1')
                    axes[plot_idx].set_ylabel('PC2')
                    plt.colorbar(scatter, ax=axes[plot_idx])

                    plot_idx += 1

    # Удаление пустых subplots
    for i in range(plot_idx, len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()
    plt.savefig('results/plots/clustering_results_pca.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_metrics_comparison(comparison_df):
    """Визуализация сравнения метрик алгоритмов"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    metrics_to_plot = ['AUC', 'Accuracy', 'Precision', 'Recall', 'F1-Score']

    for i, metric in enumerate(metrics_to_plot):
        ax = axes[i // 3, i % 3]

        # Создание столбчатой диаграммы
        pivot_data = comparison_df.pivot_table(
            values=metric,
            index='Method',
            columns='Metric'
        )

        pivot_data.plot(kind='bar', ax=ax, alpha=0.8)
        ax.set_title(f'Сравнение {metric}')
        ax.set_ylabel(metric)
        ax.legend(title='Метрика расстояния')
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    # Удаление пустого subplot
    if len(metrics_to_plot) < 6:
        fig.delaxes(axes[1, 2])

    plt.tight_layout()
    plt.savefig('results/plots/metrics_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()


def analyze_cluster_characteristics(df, best_labels, numeric_columns):
    """Анализ характеристик кластеров"""
    print("\n" + "=" * 50)
    print("АНАЛИЗ ХАРАКТЕРИСТИК КЛАСТЕРОВ")
    print("=" * 50)

    # Добавляем метки кластеров в DataFrame
    df_analysis = df.copy()
    df_analysis['cluster'] = best_labels

    # Анализ средних значений по кластерам
    cluster_means = df_analysis.groupby('cluster')[numeric_columns].mean()

    print("Средние значения признаков по кластерам (первые 5 признаков):")
    print(cluster_means.iloc[:, :5].round(4))

    # Анализ распределения настоящих меток по кластерам
    cross_tab = pd.crosstab(df_analysis['cluster'], df_analysis['label'])
    print("\nРаспределение меток по кластерам:")
    print(cross_tab)

    # Визуализация распределения меток по кластерам
    plt.figure(figsize=FIGURE_SIZE)
    cross_tab_normalized = cross_tab.div(cross_tab.sum(axis=1), axis=0)
    cross_tab_normalized.plot(kind='bar', stacked=True, ax=plt.gca())
    plt.title('Распределение меток по кластерам (нормализованное)')
    plt.xlabel('Кластер')
    plt.ylabel('Доля')
    plt.legend(title='Тип трафика', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plots/cluster_label_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

    return cluster_means, cross_tab