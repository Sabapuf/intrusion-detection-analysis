import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from config.params import RANDOM_STATE, TEST_SIZE


def preprocess_data(df, target_column):
    """
    Предобработка данных
    """
    print("\n" + "=" * 50)
    print("ПРЕДОБРАБОТКА ДАННЫХ")
    print("=" * 50)

    # Создание копии данных
    df_processed = df.copy()

    # Кодирование категориальных переменных
    categorical_columns = df_processed.select_dtypes(include=['object']).columns
    categorical_columns = [col for col in categorical_columns if col not in [target_column, 'data_source']]
    label_encoders = {}

    print("Кодирование категориальных переменных...")
    for col in categorical_columns:
        try:
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
            label_encoders[col] = le
            print(f"  Закодирован столбец: {col} ({df_processed[col].nunique()} значений)")
        except Exception as e:
            print(f"  Ошибка при кодировании {col}: {e}")
            # Удаляем проблемный столбец
            df_processed = df_processed.drop(columns=[col])

    # Создание бинарной целевой переменной
    # Предполагаем, что 'normal' или самый частый класс - нормальный трафик (0), остальное - атака (1)
    if target_column:
        unique_labels = df_processed[target_column].unique()
        print(f"Уникальные значения целевой переменной: {unique_labels}")

        # Автоматическое определение нормального трафика
        if 'normal' in str(unique_labels).lower():
            normal_mask = df_processed[target_column].astype(str).str.lower() == 'normal'
        else:
            # Берем самый частый класс как нормальный
            most_frequent = df_processed[target_column].mode()[0]
            normal_mask = df_processed[target_column] == most_frequent
            print(f"Самый частый класс '{most_frequent}' считается нормальным трафиком")

        df_processed['binary_label'] = (~normal_mask).astype(int)
        print(f"Бинарные метки: 0 (нормальный) - {normal_mask.sum()}, 1 (атака) - {(~normal_mask).sum()}")

    # Выбор числовых признаков для кластеризации
    numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
    numeric_columns = [col for col in numeric_columns if col not in ['binary_label', 'data_source']]

    print(f"\nВыбрано числовых признаков для кластеризации: {len(numeric_columns)}")
    print(f"Признаки: {list(numeric_columns)}")

    # Проверка на наличие NaN значений
    nan_columns = df_processed[numeric_columns].isnull().sum()
    if nan_columns.any():
        print("\nОбнаружены NaN значения:")
        for col, nan_count in nan_columns[nan_columns > 0].items():
            print(f"  {col}: {nan_count} NaN")
        # Заполняем NaN медианами
        df_processed[numeric_columns] = df_processed[numeric_columns].fillna(df_processed[numeric_columns].median())
        print("NaN значения заполнены медианами")

    # Масштабирование данных
    print("Масштабирование данных...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_processed[numeric_columns])

    print(f"Размерность данных после масштабирования: {X_scaled.shape}")

    return df_processed, X_scaled, numeric_columns, scaler, label_encoders


def prepare_features(df_processed, numeric_columns, target_column):
    """
    Подготовка признаков и целевых переменных
    """
    X = df_processed[numeric_columns]
    y_binary = df_processed['binary_label'] if 'binary_label' in df_processed.columns else None

    # Кодирование многоклассовой целечной переменной
    if target_column and target_column in df_processed.columns:
        label_encoder = LabelEncoder()
        y_multiclass = label_encoder.fit_transform(df_processed[target_column])
        print(f"Многоклассовые метки: {len(label_encoder.classes_)} классов")
        print(f"Классы: {label_encoder.classes_}")
    else:
        y_multiclass = None
        label_encoder = None

    return X, y_binary, y_multiclass, label_encoder