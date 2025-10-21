import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder


def preprocess_data(df, target_column):
    """
    Предобработка данных: кодирование, масштабирование, создание меток
    """
    print("\n🔧 ПРЕДОБРАБОТКА ДАННЫХ")
    print("=" * 50)

    df_processed = df.copy()

    # Кодирование категориальных переменных
    categorical_columns = df_processed.select_dtypes(include=['object']).columns
    categorical_columns = [col for col in categorical_columns if col not in [target_column, 'data_source']]

    print("🔠 Кодирование категориальных переменных...")
    label_encoders = {}
    for col in categorical_columns:
        try:
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
            label_encoders[col] = le
            print(f"   ✅ {col}: {df_processed[col].nunique()} значений")
        except Exception as e:
            print(f"   ❌ {col}: {e}")
            df_processed = df_processed.drop(columns=[col])

    # Создание бинарной целевой переменной
    if target_column and target_column in df_processed.columns:
        # Normal = 0, атаки = 1
        df_processed['binary_label'] = (df_processed[target_column] != 'Normal').astype(int)
        normal_count = (df_processed['binary_label'] == 0).sum()
        attack_count = (df_processed['binary_label'] == 1).sum()
        print(f"\n🎯 Бинарные метки:")
        print(f"   - Normal (0): {normal_count} записей")
        print(f"   - Attack (1): {attack_count} записей")

    # Выбор числовых признаков для кластеризации
    numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
    numeric_columns = [col for col in numeric_columns if col not in ['binary_label', 'data_source']]

    print(f"\n📊 Признаки для кластеризации ({len(numeric_columns)}):")
    for col in numeric_columns:
        print(f"   - {col}")

    # Обработка пропущенных значений
    nan_columns = df_processed[numeric_columns].isnull().sum()
    if nan_columns.any():
        print("\n⚠ Обнаружены пропущенные значения:")
        for col, nan_count in nan_columns[nan_columns > 0].items():
            print(f"   - {col}: {nan_count} NaN")
        df_processed[numeric_columns] = df_processed[numeric_columns].fillna(df_processed[numeric_columns].median())
        print("   ✅ NaN значения заполнены медианами")

    # Масштабирование данных
    print("\n⚖ Масштабирование данных...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_processed[numeric_columns])

    print(f"📐 Размерность после масштабирования: {X_scaled.shape}")

    return df_processed, X_scaled, numeric_columns, scaler, label_encoders