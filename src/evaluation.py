import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, roc_curve, auc, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from config.params import PLOT_STYLE, FIGURE_SIZE

plt.style.use(PLOT_STYLE)


def evaluate_binary_classification(true_labels, predictions, method_name, save_plot=False):
    """Функция для оценки бинарной классификации"""

    # ROC кривая и AUC
    fpr, tpr, thresholds = roc_curve(true_labels, predictions)
    roc_auc = auc(fpr, tpr)

    # Визуализация ROC кривой
    plt.figure(figsize=FIGURE_SIZE)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC кривая (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Случайный классификатор')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC кривая для {method_name}')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)

    if save_plot:
        filename = f"results/plots/roc_{method_name.replace(' ', '_').lower()}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')

    plt.show()

    # Дополнительные метрики
    precision = precision_score(true_labels, predictions)
    recall = recall_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions)
    accuracy = np.mean(predictions == true_labels)

    metrics = {
        'auc': roc_auc,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

    print(f"{method_name}:")
    print(f"  AUC = {roc_auc:.4f}")
    print(f"  Accuracy = {accuracy:.4f}")
    print(f"  Precision = {precision:.4f}")
    print(f"  Recall = {recall:.4f}")
    print(f"  F1-Score = {f1:.4f}")
    print("-" * 50)

    return metrics


def perform_binary_classification_evaluation(clustering_results, true_labels):
    """Выполнение оценки бинарной классификации для всех методов"""
    print("\n" + "=" * 50)
    print("ОЦЕНКА БИНАРНОЙ КЛАССИФИКАЦИИ")
    print("=" * 50)

    all_metrics = {}

    for method_name, results in clustering_results.items():
        print(f"\n--- {method_name} ---")
        method_metrics = {}

        for metric, labels in results.items():
            # Преобразование в бинарные метки (предполагаем, что кластер 0 - нормальный трафик)
            binary_predictions = (labels != 0).astype(int)

            metrics_dict = evaluate_binary_classification(
                true_labels, binary_predictions,
                f"{method_name} ({metric})",
                save_plot=True
            )
            method_metrics[metric] = metrics_dict

        all_metrics[method_name] = method_metrics

    return all_metrics


def compare_algorithms(metrics_results):
    """Сравнение эффективности алгоритмов"""
    print("\n" + "=" * 50)
    print("СРАВНЕНИЕ АЛГОРИТМОВ")
    print("=" * 50)

    comparison_data = []

    for method_name, method_metrics in metrics_results.items():
        for metric, metrics_dict in method_metrics.items():
            comparison_data.append({
                'Method': method_name,
                'Metric': metric,
                'AUC': metrics_dict['auc'],
                'Accuracy': metrics_dict['accuracy'],
                'Precision': metrics_dict['precision'],
                'Recall': metrics_dict['recall'],
                'F1-Score': metrics_dict['f1_score']
            })

    comparison_df = pd.DataFrame(comparison_data)

    # Сохранение результатов
    comparison_df.to_csv('results/metrics/algorithm_comparison.csv', index=False)

    print("Сравнительная таблица метрик:")
    print(comparison_df.round(4))

    return comparison_df


def create_summary_report(comparison_df, optimal_k):
    """Создание итогового отчета"""
    print("\n" + "=" * 80)
    print("ИТОГОВЫЙ ОТЧЕТ")
    print("=" * 80)

    # Лучший алгоритм по AUC
    best_auc_row = comparison_df.loc[comparison_df['AUC'].idxmax()]

    print(f"\n1. ОПТИМАЛЬНОЕ ЧИСЛО КЛАСТЕРОВ: {optimal_k}")

    print("\n2. ЛУЧШИЙ АЛГОРИТМ:")
    print(f"   {best_auc_row['Method']} с метрикой {best_auc_row['Metric']}")
    print(f"   AUC: {best_auc_row['AUC']:.4f}")
    print(f"   Accuracy: {best_auc_row['Accuracy']:.4f}")
    print(f"   F1-Score: {best_auc_row['F1-Score']:.4f}")

    print("\n3. СРАВНЕНИЕ МЕТРИК РАССТОЯНИЯ:")
    metric_comparison = comparison_df.groupby('Metric')['AUC'].mean().sort_values(ascending=False)
    for metric, avg_auc in metric_comparison.items():
        print(f"   {metric}: средний AUC = {avg_auc:.4f}")

    print("\n4. СРАВНЕНИЕ АЛГОРИТМОВ:")
    algorithm_comparison = comparison_df.groupby('Method')['AUC'].mean().sort_values(ascending=False)
    for algorithm, avg_auc in algorithm_comparison.items():
        quality = "Отличное" if avg_auc > 0.9 else "Хорошее" if avg_auc > 0.8 else "Удовлетворительное" if avg_auc > 0.7 else "Плохое"
        print(f"   {algorithm}: средний AUC = {avg_auc:.4f} ({quality})")

    print("\n5. РЕКОМЕНДАЦИИ:")
    if best_auc_row['AUC'] > 0.8:
        print("   ✓ Качество кластеризации достаточно высокое для практического применения")
        print("   ✓ Рекомендуется использовать лучший алгоритм для обнаружения аномалий")
    else:
        print("   ⚠ Качество кластеризации требует улучшения")
        print("   ✓ Рекомендуется дополнительная предобработка данных")
        print("   ✓ Рассмотрите возможность выбора других признаков")