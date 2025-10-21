import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_curve, auc, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns


def compare_algorithms(metrics_dict):
    """
    Сравнение метрик разных алгоритмов
    """
    print("\n🏆 СРАВНЕНИЕ АЛГОРИТМОВ")
    print("=" * 50)

    # Создание DataFrame для сравнения
    comparison_data = []
    for algorithm, metrics in metrics_dict.items():
        row = {'Algorithm': algorithm}
        row.update(metrics)
        comparison_data.append(row)

    df_comparison = pd.DataFrame(comparison_data)

    # Вывод таблицы сравнения
    print("📊 Сравнительная таблица метрик:")
    print(df_comparison.round(4))

    # Визуализация сравнения
    metrics_to_plot = ['auc', 'accuracy', 'precision', 'recall', 'f1_score']
    available_metrics = [m for m in metrics_to_plot if m in df_comparison.columns]

    if len(available_metrics) > 0:
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()

        for i, metric in enumerate(available_metrics):
            if i < len(axes):
                ax = axes[i]
                algorithms = df_comparison['Algorithm']
                values = df_comparison[metric]

                bars = ax.bar(algorithms, values, color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12'][:len(algorithms)])
                ax.set_title(f'{metric.upper()} Comparison')
                ax.set_ylabel(metric.upper())
                ax.set_ylim(0, 1)

                # Добавление значений на столбцы
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                            f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

                ax.grid(True, alpha=0.3, axis='y')

        # Удаление пустых subplots
        for i in range(len(available_metrics), len(axes)):
            fig.delaxes(axes[i])

        plt.tight_layout()
        plt.savefig('results/plots/algorithm_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()

    # Сохранение результатов сравнения
    df_comparison.to_csv('results/metrics/algorithm_comparison.csv', index=False)
    print("✅ Результаты сравнения сохранены в 'results/metrics/algorithm_comparison.csv'")


# Остальная часть evaluation.py остается без изменений
def evaluate_binary_classification(true_labels, predictions, method_name):
    """
    Улучшенная оценка бинарной классификации
    """
    print(f"\n📊 ОЦЕНКА КАЧЕСТВА КЛАССИФИКАЦИИ: {method_name}")
    print("=" * 50)

    # Проверка на сбалансированность предсказаний
    unique_pred, counts_pred = np.unique(predictions, return_counts=True)
    print(f"📈 Распределение предсказаний:")
    for pred, count in zip(unique_pred, counts_pred):
        print(f"   - Класс {pred}: {count} ({count / len(predictions) * 100:.1f}%)")

    # Расчет метрик
    fpr, tpr, thresholds = roc_curve(true_labels, predictions)
    roc_auc = auc(fpr, tpr)

    precision = precision_score(true_labels, predictions, zero_division=0)
    recall = recall_score(true_labels, predictions, zero_division=0)
    f1 = f1_score(true_labels, predictions, zero_division=0)
    accuracy = np.mean(predictions == true_labels)

    # Матрица ошибок
    cm = confusion_matrix(true_labels, predictions)

    # Визуализация ROC-кривой и матрицы ошибок
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # ROC-кривая
    ax1.plot(fpr, tpr, color='darkorange', lw=3,
             label=f'ROC кривая (AUC = {roc_auc:.4f})', alpha=0.8)
    ax1.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.7,
             label='Случайный классификатор')

    ax1.set_xlim([-0.01, 1.01])
    ax1.set_ylim([-0.01, 1.01])
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title(f'ROC-кривая: {method_name}')
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)

    # Матрица ошибок
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2,
                xticklabels=['Normal', 'Attack'],
                yticklabels=['Normal', 'Attack'])
    ax2.set_xlabel('Предсказанные метки')
    ax2.set_ylabel('Истинные метки')
    ax2.set_title(f'Матрица ошибок: {method_name}')

    plt.tight_layout()
    plt.savefig(f'results/plots/roc_cm_{method_name.replace(" ", "_").lower()}.png',
                dpi=300, bbox_inches='tight')
    plt.show()

    # Вывод метрик в консоль
    print("📈 МЕТРИКИ КАЧЕСТВА:")
    print(f"   - AUC: {roc_auc:.4f}")
    print(f"   - Accuracy: {accuracy:.4f}")
    print(f"   - Precision: {precision:.4f}")
    print(f"   - Recall: {recall:.4f}")
    print(f"   - F1-Score: {f1:.4f}")

    # Интерпретация результатов
    print("\n💡 ИНТЕРПРЕТАЦИЯ:")
    if roc_auc > 0.8:
        print("   ✅ Отличное качество классификации")
    elif roc_auc > 0.7:
        print("   ⚠ Хорошее качество классификации")
    elif roc_auc > 0.6:
        print("   ⚠ Удовлетворительное качество")
    else:
        print("   ❌ Низкое качество классификации")

    print("-" * 50)

    return {
        'auc': roc_auc,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm
    }