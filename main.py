import os
import sys

# Добавление пути к src в PYTHONPATH
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
sys.path.insert(0, src_path)

# Импорт функций из модулей
from data_loading import load_data, explore_data
from preprocessing import preprocess_data
from clustering import find_optimal_clusters, perform_kmeans_clustering
from evaluation import evaluate_binary_classification
from visualization import visualize_clustering_results, analyze_cluster_characteristics, create_summary_report


def create_directories():
    """Создание необходимых директорий"""
    directories = ['data', 'results/plots', 'results/metrics']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"📁 Создана директория: {directory}")


def main():
    """Основная функция выполнения лабораторной работы"""
    print("=" * 80)
    print("🎓 ЛАБОРАТОРНАЯ РАБОТА: КЛАСТЕРИЗАЦИЯ K-MEANS")
    print("=" * 80)

    # Создание директорий
    create_directories()

    try:
        # 1. Загрузка и анализ данных
        print("\n" + "🔍 ЭТАП 1: ЗАГРУЗКА И АНАЛИЗ ДАННЫХ" + "=" * 40)
        df = load_data()
        df, numeric_columns, categorical_columns, target_column = explore_data(df)

        # 2. Предобработка данных
        print("\n" + "🔧 ЭТАП 2: ПРЕДОБРАБОТКА ДАННЫХ" + "=" * 40)
        df_processed, X_scaled, numeric_columns, scaler, label_encoders = preprocess_data(df, target_column)

        # 3. Определение оптимального числа кластеров
        print("\n" + "🎯 ЭТАП 3: ОПТИМАЛЬНОЕ ЧИСЛО КЛАСТЕРОВ" + "=" * 40)
        optimal_k, wcss, silhouette_scores = find_optimal_clusters(X_scaled)

        # 4. K-means кластеризация
        print("\n" + "🔮 ЭТАП 4: K-MEANS КЛАСТЕРИЗАЦИЯ" + "=" * 40)
        labels, kmeans, silhouette = perform_kmeans_clustering(X_scaled, optimal_k)

        # 5. Визуализация результатов
        print("\n" + "🎨 ЭТАП 5: ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ" + "=" * 40)
        visualize_clustering_results(X_scaled, labels, "K-means")

        # 6. Оценка бинарной классификации
        print("\n" + "📊 ЭТАП 6: ОЦЕНКА КАЧЕСТВА" + "=" * 40)
        metrics = None
        if 'binary_label' in df_processed.columns:
            # ДОБАВЛЯЕМ МЕТКИ КЛАСТЕРОВ В DATAFRAME
            df_processed = df_processed.copy()
            df_processed['cluster'] = labels

            # Анализируем состав кластеров для определения какой кластер соответствует атакам
            cluster_analysis = df_processed.groupby('cluster')['binary_label'].mean()
            print(f"📊 Анализ кластеров:")
            for cluster, attack_ratio in cluster_analysis.items():
                print(f"   - Кластер {cluster}: {attack_ratio:.1%} атак")

            # Определяем кластер с наибольшей долей атак
            attack_cluster = cluster_analysis.idxmax()
            print(f"🎯 Кластер с наибольшей долей атак: {attack_cluster}")

            # Преобразуем метки кластеров в бинарные
            binary_predictions = (labels == attack_cluster).astype(int)

            metrics = evaluate_binary_classification(
                df_processed['binary_label'].values,
                binary_predictions,
                "K-means"
            )
        else:
            print("⚠ Бинарные метки не найдены, оценка классификации пропущена")
            metrics = {'silhouette': silhouette}

        # 7. Анализ характеристик кластеров
        print("\n" + "🔍 ЭТАП 7: АНАЛИЗ КЛАСТЕРОВ" + "=" * 40)
        cluster_means, cross_tab = analyze_cluster_characteristics(df_processed, labels, numeric_columns)

        # 8. Итоговый отчет
        print("\n" + "📋 ЭТАП 8: ИТОГОВЫЙ ОТЧЕТ" + "=" * 40)
        create_summary_report(metrics, optimal_k, df, silhouette)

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