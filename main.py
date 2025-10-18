import os
import sys
import numpy as np

# Добавление пути к src в PYTHONPATH
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
sys.path.insert(0, src_path)

# Теперь импортируем модули
try:
    from data_loading import load_data, explore_data
    from preprocessing import preprocess_data, prepare_features
    from clustering import (
        find_optimal_clusters,
        perform_kmeans_clustering,
        perform_kmeans_plus_plus,
        perform_agglomerative_clustering,
        create_dendrogram
    )
    from evaluation import (
        perform_binary_classification_evaluation,
        compare_algorithms,
        create_summary_report
    )
    from visualization import (
        visualize_clustering_results,
        plot_metrics_comparison,
        analyze_cluster_characteristics
    )
except ImportError as e:
    print(f"Ошибка импорта: {e}")
    print("Убедитесь, что все файлы в папке src созданы корректно")
    sys.exit(1)


def create_directories():
    """Создание необходимых директорий"""
    directories = [
        'data',
        'results/plots',
        'results/metrics',
        'config'
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Создана/проверена директория: {directory}")


def main():
    print("=" * 80)
    print("ЛАБОРАТОРНАЯ РАБОТА: КЛАСТЕРИЗАЦИЯ ДАННЫХ ОБНАРУЖЕНИЯ ВТОРЖЕНИЙ")
    print("=" * 80)

    create_directories()

    try:
        # 1. Загрузка данных
        print("\n1. ЗАГРУЗКА ДАННЫХ")
        df = load_data()
        print("✓ Данные загружены")

        df, numeric_columns, categorical_columns, target_column = explore_data(df)
        print("✓ Анализ данных завершен")

        # 2. Предобработка данных
        print("\n2. ПРЕДОБРАБОТКА ДАННЫХ")
        df_processed, X_scaled, numeric_columns, scaler, label_encoders = preprocess_data(df, target_column)
        print("✓ Предобработка завершена")

        X, y_binary, y_multiclass, label_encoder = prepare_features(df_processed, numeric_columns, target_column)
        print("✓ Признаки подготовлены")

        # 3. Определение оптимального числа кластеров
        print("\n3. ОПРЕДЕЛЕНИЕ ОПТИМАЛЬНОГО ЧИСЛА КЛАСТЕРОВ")
        optimal_k, wcss, silhouette_scores = find_optimal_clusters(X_scaled)
        print(f"✓ Оптимальное число кластеров найдено: {optimal_k}")

        # 4. Выполнение кластеризации различными методами
        print("\n4. ВЫПОЛНЕНИЕ КЛАСТЕРИЗАЦИИ")
        kmeans_results = perform_kmeans_clustering(X_scaled, optimal_k)
        kmeans_plus_results = perform_kmeans_plus_plus(X_scaled, optimal_k)
        agg_results = perform_agglomerative_clustering(X_scaled, optimal_k)

        # Создание дендрограммы
        create_dendrogram(X_scaled)

        # Объединение всех результатов
        clustering_results = {
            'K-means': kmeans_results,
            'K-means++': kmeans_plus_results,
            'Agglomerative': agg_results
        }

        # 5. Оценка бинарной классификации (только если есть бинарные метки)
        if y_binary is not None:
            print("\n5. ОЦЕНКА КАЧЕСТВА КЛАССИФИКАЦИИ")
            metrics_results = perform_binary_classification_evaluation(clustering_results, y_binary)

            # 6. Сравнение алгоритмов
            print("\n6. СРАВНЕНИЕ АЛГОРИТМОВ")
            comparison_df = compare_algorithms(metrics_results)
        else:
            print("\n5. Пропуск оценки бинарной классификации (нет бинарных меток)")
            comparison_df = None

        # 7. Визуализация результатов
        print("\n7. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ")
        visualize_clustering_results(X_scaled, clustering_results, ['K-means', 'K-means++', 'Agglomerative'])

        if comparison_df is not None:
            plot_metrics_comparison(comparison_df)

        # 8. Анализ характеристик кластеров для лучшего алгоритма
        print("\n8. АНАЛИЗ ХАРАКТЕРИСТИК КЛАСТЕРОВ")
        best_algorithm = 'K-means++'
        best_metric = 'euclidean'
        best_labels = clustering_results[best_algorithm][best_metric]

        cluster_means, cross_tab = analyze_cluster_characteristics(
            df_processed, best_labels, numeric_columns
        )

        # 9. Итоговый отчет
        print("\n9. ИТОГОВЫЙ ОТЧЕТ")
        if comparison_df is not None:
            create_summary_report(comparison_df, optimal_k)
        else:
            print("Кластеризация завершена успешно!")
            print(f"Оптимальное число кластеров: {optimal_k}")
            print(f"Использованные алгоритмы: K-means, K-means++, Agglomerative Clustering")

        print("\n" + "=" * 80)
        print("ЛАБОРАТОРНАЯ РАБОТА УСПЕШНО ЗАВЕРШЕНА!")
        print("=" * 80)

    except Exception as e:
        print(f"Произошла ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()