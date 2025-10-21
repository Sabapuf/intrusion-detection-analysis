import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns


class AutoencoderAnomalyDetection:
    """Упрощенный автокодировщик для обнаружения аномалий"""

    def __init__(self, contamination=0.1):
        self.contamination = contamination
        self.threshold = None

    def train_detect(self, X, df_processed):
        """Обнаружение аномалий с помощью изоляционного леса"""
        try:
            from sklearn.ensemble import IsolationForest

            print("🧠 Обучение Isolation Forest для обнаружения аномалий...")

            # Используем Isolation Forest вместо автокодировщика
            iso_forest = IsolationForest(
                contamination=self.contamination,
                random_state=42,
                n_estimators=100
            )

            predictions = iso_forest.fit_predict(X)
            # Преобразуем метки: 1 = норма, -1 = аномалия -> 0 = норма, 1 = аномалия
            binary_predictions = (predictions == -1).astype(int)

            # Оценка качества
            metrics = {}
            if 'binary_label' in df_processed.columns:
                true_labels = df_processed['binary_label'].values
                metrics = {
                    'precision': precision_score(true_labels, binary_predictions, zero_division=0),
                    'recall': recall_score(true_labels, binary_predictions, zero_division=0),
                    'f1_score': f1_score(true_labels, binary_predictions, zero_division=0),
                    'auc': roc_auc_score(true_labels, binary_predictions),
                    'accuracy': np.mean(binary_predictions == true_labels)
                }

                print("📊 Isolation Forest - метрики:")
                print(f"   - AUC: {metrics['auc']:.4f}")
                print(f"   - Accuracy: {metrics['accuracy']:.4f}")
                print(f"   - Precision: {metrics['precision']:.4f}")
                print(f"   - Recall: {metrics['recall']:.4f}")
                print(f"   - F1-Score: {metrics['f1_score']:.4f}")

            return metrics

        except ImportError:
            print("❌ Isolation Forest не доступен, используем упрощенный метод...")
            return self._simple_anomaly_detection(X, df_processed)

    def _simple_anomaly_detection(self, X, df_processed):
        """Упрощенный метод обнаружения аномалий"""
        print("🧠 Использование упрощенного метода обнаружения аномалий...")

        # Используем расстояние до центроида как меру аномальности
        centroid = np.mean(X, axis=0)
        distances = np.linalg.norm(X - centroid, axis=1)

        # Определяем порог для аномалий
        threshold = np.percentile(distances, 100 * (1 - self.contamination))
        predictions = (distances > threshold).astype(int)

        # Оценка качества
        metrics = {}
        if 'binary_label' in df_processed.columns:
            true_labels = df_processed['binary_label'].values
            metrics = {
                'precision': precision_score(true_labels, predictions, zero_division=0),
                'recall': recall_score(true_labels, predictions, zero_division=0),
                'f1_score': f1_score(true_labels, predictions, zero_division=0),
                'auc': roc_auc_score(true_labels, distances),
                'accuracy': np.mean(predictions == true_labels)
            }

            print("📊 Упрощенный метод - метрики:")
            print(f"   - AUC: {metrics['auc']:.4f}")
            print(f"   - Accuracy: {metrics['accuracy']:.4f}")
            print(f"   - Precision: {metrics['precision']:.4f}")
            print(f"   - Recall: {metrics['recall']:.4f}")
            print(f"   - F1-Score: {metrics['f1_score']:.4f}")

        return metrics

    def plot_training_history(self):
        """Заглушка для совместимости"""
        print("📊 Визуализация для Isolation Forest не доступна")


class NeuralNetworkClassifier:
    """Нейронная сеть на основе sklearn"""

    def __init__(self, hidden_layer_sizes=(100, 50)):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.model = None

    def train_evaluate(self, X, y, test_size=0.2):
        """Обучение и оценка MLP классификатора"""
        print("🧠 Обучение MLP классификатора...")

        # Разделение на обучающую и тестовую выборки
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        try:
            # Создание и обучение MLP классификатора
            self.model = MLPClassifier(
                hidden_layer_sizes=self.hidden_layer_sizes,
                random_state=42,
                max_iter=1000,
                early_stopping=True,
                validation_fraction=0.1
            )

            self.model.fit(X_train, y_train)

            # Предсказание на тестовой выборке
            y_pred_proba = self.model.predict_proba(X_test)[:, 1]
            y_pred = (y_pred_proba > 0.5).astype(int)

            # Расчет метрик
            metrics = {
                'accuracy': np.mean(y_pred == y_test),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'f1_score': f1_score(y_test, y_pred, zero_division=0),
                'auc': roc_auc_score(y_test, y_pred_proba)
            }

            print("📊 MLP классификатор - метрики:")
            print(f"   - AUC: {metrics['auc']:.4f}")
            print(f"   - Accuracy: {metrics['accuracy']:.4f}")
            print(f"   - Precision: {metrics['precision']:.4f}")
            print(f"   - Recall: {metrics['recall']:.4f}")
            print(f"   - F1-Score: {metrics['f1_score']:.4f}")

            # Визуализация кривой обучения
            self._plot_learning_curve()

            return metrics

        except Exception as e:
            print(f"❌ Ошибка при обучении MLP: {e}")
            print("💡 Используем Random Forest вместо MLP...")
            return self._fallback_classifier(X_train, X_test, y_train, y_test)

    def _fallback_classifier(self, X_train, X_test, y_train, y_test):
        """Резервный классификатор (Random Forest)"""
        from sklearn.ensemble import RandomForestClassifier

        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)

        y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba > 0.5).astype(int)

        metrics = {
            'accuracy': np.mean(y_pred == y_test),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'auc': roc_auc_score(y_test, y_pred_proba)
        }

        print("📊 Random Forest (резервный) - метрики:")
        print(f"   - AUC: {metrics['auc']:.4f}")
        print(f"   - Accuracy: {metrics['accuracy']:.4f}")
        print(f"   - Precision: {metrics['precision']:.4f}")
        print(f"   - Recall: {metrics['recall']:.4f}")
        print(f"   - F1-Score: {metrics['f1_score']:.4f}")

        return metrics

    def _plot_learning_curve(self):
        """Визуализация кривой обучения"""
        if self.model and hasattr(self.model, 'loss_curve_'):
            plt.figure(figsize=(10, 6))
            plt.plot(self.model.loss_curve_)
            plt.title('Кривая обучения MLP')
            plt.xlabel('Итерации')
            plt.ylabel('Loss')
            plt.grid(True, alpha=0.3)
            plt.savefig('results/plots/mlp_learning_curve.png', dpi=300, bbox_inches='tight')
            plt.show()

    def plot_training_history(self):
        """Визуализация процесса обучения"""
        self._plot_learning_curve()