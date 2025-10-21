import os
import sys
import warnings

warnings.filterwarnings('ignore')

# Добавление пути к src в PYTHONPATH
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
sys.path.insert(0, src_path)

# Импорт функций из модулей
try:
    from data_loading import load_data, explore_data, create_scatter_matrix
    from preprocessing import preprocess_data
    from clustering import find_optimal_clusters, perform_kmeans_clustering
    from neural_networks import AutoencoderAnomalyDetection, NeuralNetworkClassifier
    from evaluation import evaluate_binary_classification, compare_algorithms
    from visualization import (visualize_clustering_results,
                               analyze_cluster_characteristics,
                               create_summary_report,
                               plot_neural_network_results)
except ImportError as e:
    print(f"❌ Ошибка импорта: {e}")
    print("💡 Убедитесь, что все файлы находятся в папке src/")
    sys.exit(1)


def create_directories():
    """Создание необходимых директорий"""
    directories = ['data', 'results/plots', 'results/metrics', 'models']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"📁 Создана директория: {directory}")


def main():
    """Основная функция выполнения лабораторной работы"""
    print("=" * 80)
    print("🎓 ЛАБОРАТОРНАЯ РАБОТА: КЛАСТЕРИЗАЦИЯ K-MEANS И МАШИННОЕ ОБУЧЕНИЕ")
    print("=" * 80)

    # Создание директорий
    create_directories()

    try:
        # 1. Загрузка и анализ данных
        print("\n" + "🔍 ЭТАП 1: ЗАГРУЗКА И АНАЛИЗ ДАННЫХ" + "=" * 40)
        df = load_data()
        df, numeric_columns, categorical_columns, target_column = explore_data(df)

        # Визуализация взаимосвязей между переменными
        if len(numeric_columns) > 1:
            create_scatter_matrix(df, numeric_columns)
        else:
            print("⚠ Недостаточно числовых признаков для scatter matrix")

        # 2. Предобработка данных
        print("\n" + "🔧 ЭТАП 2: ПРЕДОБРАБОТКА ДАННЫХ" + "=" * 40)
        df_processed, X_scaled, numeric_columns, scaler, label_encoders = preprocess_data(df, target_column)

        # 3. Определение оптимального числа кластеров
        print("\n" + "🎯 ЭТАП 3: ОПТИМАЛЬНОЕ ЧИСЛО КЛАСТЕРОВ" + "=" * 40)
        optimal_k, wcss, silhouette_scores = find_optimal_clusters(X_scaled)

        # 4. K-means кластеризация
        print("\n" + "🔮 ЭТАП 4: K-MEANS КЛАСТЕРИЗАЦИЯ" + "=" * 40)
        kmeans_labels, kmeans_model, kmeans_silhouette = perform_kmeans_clustering(X_scaled, optimal_k)

        # 5. Машинное обучение для обнаружения аномалий
        print("\n" + "🤖 ЭТАП 5: МАШИННОЕ ОБУЧЕНИЕ" + "=" * 40)

        # Обнаружение аномалий
        autoencoder = AutoencoderAnomalyDetection()
        autoencoder_metrics = autoencoder.train_detect(X_scaled, df_processed)

        # Классификация (если есть метки)
        nn_metrics = None
        if 'binary_label' in df_processed.columns:
            nn_classifier = NeuralNetworkClassifier()
            nn_metrics = nn_classifier.train_evaluate(X_scaled, df_processed['binary_label'].values)

        # 6. Визуализация результатов
        print("\n" + "🎨 ЭТАП 6: ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ" + "=" * 40)
        visualize_clustering_results(X_scaled, kmeans_labels, "K-means")

        # Визуализация для ML методов
        if 'binary_label' in df_processed.columns:
            plot_neural_network_results(autoencoder, nn_classifier)
        else:
            plot_neural_network_results(autoencoder)

        # 7. Оценка бинарной классификации для K-means
        print("\n" + "📊 ЭТАП 7: ОЦЕНКА КАЧЕСТВА" + "=" * 40)
        kmeans_metrics = None
        if 'binary_label' in df_processed.columns:
            df_processed = df_processed.copy()
            df_processed['cluster'] = kmeans_labels

            cluster_analysis = df_processed.groupby('cluster')['binary_label'].mean()
            print(f"📊 Анализ кластеров:")
            for cluster, attack_ratio in cluster_analysis.items():
                print(f"   - Кластер {cluster}: {attack_ratio:.1%} атак")

            attack_cluster = cluster_analysis.idxmax()
            print(f"🎯 Кластер с наибольшей долей атак: {attack_cluster}")

            binary_predictions = (kmeans_labels == attack_cluster).astype(int)
            kmeans_metrics = evaluate_binary_classification(
                df_processed['binary_label'].values,
                binary_predictions,
                "K-means"
            )
            kmeans_metrics['silhouette'] = kmeans_silhouette
        else:
            print("⚠ Бинарные метки не найдены, оценка классификации пропущена")
            kmeans_metrics = {'silhouette': kmeans_silhouette}

        # 8. Сравнение алгоритмов
        print("\n" + "🏆 ЭТАП 8: СРАВНЕНИЕ АЛГОРИТМОВ" + "=" * 40)
        if 'binary_label' in df_processed.columns:
            all_metrics = {
                'K-means': kmeans_metrics,
                'Anomaly Detection': autoencoder_metrics
            }
            if nn_metrics:
                all_metrics['ML Classifier'] = nn_metrics

            compare_algorithms(all_metrics)

        # 9. Анализ характеристик кластеров
        print("\n" + "🔍 ЭТАП 9: АНАЛИЗ КЛАСТЕРОВ" + "=" * 40)
        cluster_means, cross_tab = analyze_cluster_characteristics(df_processed, kmeans_labels, numeric_columns)

        # 10. Итоговый отчет
        print("\n" + "📋 ЭТАП 10: ИТОГОВЫЙ ОТЧЕТ" + "=" * 40)
        create_summary_report(kmeans_metrics, optimal_k, df, kmeans_silhouette)

        print("\n" + "=" * 80)
        print("🎉 ЛАБОРАТОРНАЯ РАБОТА УСПЕШНО ЗАВЕРШЕНА!")
        print("=" * 80)

    except Exception as e:
        print(f"\n❌ Произошла ошибка: {e}")
        import traceback
        traceback.print_exc()
        print("\n💡 Для решения проблемы:")
        print("   - Убедитесь, что файлы данных находятся в папке 'data/'")
        print("   - Проверьте, что установлены все зависимости")
        print("   - Убедитесь, что данные имеют правильный формат")


if __name__ == "__main__":
    main()