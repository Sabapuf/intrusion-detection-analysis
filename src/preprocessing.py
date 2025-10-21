import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif


def preprocess_data(df, target_column):
    """
    Улучшенная предобработка данных с отбором признаков
    """
    print("\n🔧 ПРЕДОБРАБОТКА ДАННЫХ")
    print("=" * 50)

    df_processed = df.copy()

    # УДАЛЯЕМ IP-АДРЕСА - они не несут полезной информации для кластеризации
    print("🗑 Удаление IP-адресов...")
    df_processed = df_processed.drop(columns=['Source_IP', 'Destination_IP'], errors='ignore')

    # Кодирование только полезных категориальных переменных
    useful_categorical = ['Request_Type', 'Protocol', 'User_Agent', 'Status']
    categorical_columns = [col for col in useful_categorical if col in df_processed.columns]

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

        # Балансировка данных (undersampling majority class)
        if attack_count > 0 and normal_count > attack_count:
            normal_indices = df_processed[df_processed['binary_label'] == 0].index
            attack_indices = df_processed[df_processed['binary_label'] == 1].index

            # Берем случайную подвыборку из нормального трафика
            np.random.seed(42)
            normal_sample_size = min(len(attack_indices) * 2, len(normal_indices))
            normal_sample = np.random.choice(normal_indices, size=normal_sample_size, replace=False)

            balanced_indices = np.concatenate([normal_sample, attack_indices])
            df_processed = df_processed.loc[balanced_indices].reset_index(drop=True)

            print(f"📊 Балансировка данных:")
            print(f"   - После балансировки: {len(df_processed)} записей")
            print(f"   - Normal: {(df_processed['binary_label'] == 0).sum()}")
            print(f"   - Attack: {(df_processed['binary_label'] == 1).sum()}")

    # Выбор числовых признаков (без IP-адресов)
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

    # Отбор наиболее информативных признаков
    if 'binary_label' in df_processed.columns and len(numeric_columns) > 3:
        print("\n🎯 Отбор наиболее информативных признаков...")
        X_temp = df_processed[numeric_columns]
        y_temp = df_processed['binary_label']

        # Используем только признаки с конечными значениями
        valid_features = []
        for col in numeric_columns:
            if np.isfinite(X_temp[col]).all():
                valid_features.append(col)

        if len(valid_features) >= 3:
            X_temp_valid = X_temp[valid_features]
            selector = SelectKBest(score_func=f_classif, k=min(5, len(valid_features)))
            selector.fit(X_temp_valid, y_temp)

            # Выбираем признаки с лучшими scores
            feature_scores = pd.DataFrame({
                'feature': valid_features,
                'score': selector.scores_
            }).sort_values('score', ascending=False)

            print("📈 Важность признаков:")
            for _, row in feature_scores.iterrows():
                print(f"   - {row['feature']}: {row['score']:.2f}")

            # Берем топ-5 признаков
            selected_features = feature_scores.head(5)['feature'].tolist()
            numeric_columns = [col for col in numeric_columns if col in selected_features]
            print(f"✅ Выбраны признаки: {numeric_columns}")
        else:
            print("⚠ Недостаточно валидных признаков для отбора")

    # Масштабирование данных
    print("\n⚖ Масштабирование данных...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_processed[numeric_columns])

    print(f"📐 Размерность после масштабирования: {X_scaled.shape}")

    return df_processed, X_scaled, numeric_columns, scaler, label_encoders