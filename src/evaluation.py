import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_score, recall_score, f1_score


def evaluate_binary_classification(true_labels, predictions, method_name):
    """
    Оценка качества бинарной классификации с построением ROC-кривой
    """
    print(f"\n📊 ОЦЕНКА КАЧЕСТВА КЛАССИФИКАЦИИ: {method_name}")
    print("=" * 50)

    # Расчет метрик
    fpr, tpr, thresholds = roc_curve(true_labels, predictions)
    roc_auc = auc(fpr, tpr)

    precision = precision_score(true_labels, predictions)
    recall = recall_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions)
    accuracy = np.mean(predictions == true_labels)

    # Визуализация ROC-кривой
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=3,
             label=f'ROC кривая (AUC = {roc_auc:.4f})', alpha=0.8)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.7,
             label='Случайный классификатор')

    # Настройка графика
    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.01])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'📈 ROC-кривая: {method_name}', fontsize=14)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)

    # Добавление информации о метриках
    textstr = '\n'.join((
        f'Accuracy: {accuracy:.4f}',
        f'Precision: {precision:.4f}',
        f'Recall: {recall:.4f}',
        f'F1-Score: {f1:.4f}'
    ))
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    plt.text(0.6, 0.25, textstr, fontsize=10, verticalalignment='top', bbox=props)

    plt.tight_layout()
    plt.savefig(f'results/plots/roc_{method_name.replace(" ", "_").lower()}.png',
                dpi=300, bbox_inches='tight')
    plt.show()

    # Вывод метрик в консоль
    print("📈 МЕТРИКИ КАЧЕСТВА:")
    print(f"   - AUC: {roc_auc:.4f}")
    print(f"   - Accuracy: {accuracy:.4f}")
    print(f"   - Precision: {precision:.4f}")
    print(f"   - Recall: {recall:.4f}")
    print(f"   - F1-Score: {f1:.4f}")
    print("-" * 50)

    return {
        'auc': roc_auc,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }