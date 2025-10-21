import pandas as pd
import numpy as np
import os


def load_data():
    """
    Загрузка и объединение данных из CSV файлов
    """
    print("📊 ЗАГРУЗКА ДАННЫХ")
    print("=" * 50)

    # Список файлов для загрузки
    files_to_try = [
        "data/AI_Network_logs.csv",
        "data/WB_Time_Series_Network_logs.csv"
    ]

    all_data = []

    for file_path in files_to_try:
        if os.path.exists(file_path):
            try:
                print(f"📁 Загрузка {file_path}...")
                df = pd.read_csv(file_path)
                df['data_source'] = os.path.basename(file_path)
                all_data.append(df)
                print(f"   ✅ Успешно: {len(df)} строк, {len(df.columns)} столбцов")
            except Exception as e:
                print(f"   ❌ Ошибка: {e}")
        else:
            print(f"   ⚠ Файл {file_path} не найден")

    if not all_data:
        raise FileNotFoundError("❌ Не удалось загрузить ни один файл!")

    # Объединяем данные
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"\n📈 Объединенный датасет: {combined_df.shape[0]} строк, {combined_df.shape[1]} столбцов")

    return combined_df


def explore_data(df):
    """
    Детальный анализ и исследование данных
    """
    print("\n🔍 АНАЛИЗ ДАННЫХ")
    print("=" * 50)

    print(f"📏 Размер данных: {df.shape}")

    # Основная информация
    print(f"\n📋 Первые 5 строк:")
    print(df.head())

    print(f"\nℹ Информация о данных:")
    print(df.info())

    print(f"\n📊 Статистическое описание:")
    print(df.describe())

    # Анализ признаков
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    print(f"\n🔢 Числовые признаки ({len(numeric_columns)}):")
    for col in numeric_columns:
        print(f"   - {col}: {df[col].dtype}")

    categorical_columns = df.select_dtypes(include=['object']).columns
    categorical_columns = [col for col in categorical_columns if col != 'data_source']
    print(f"\n📝 Категориальные признаки ({len(categorical_columns)}):")
    for col in categorical_columns:
        unique_vals = df[col].nunique()
        print(f"   - {col}: {unique_vals} уникальных значений")
        if unique_vals <= 10:
            print(f"     Значения: {df[col].unique()}")

    # Определение целевой переменной
    target_column = 'Scan_Type' if 'Scan_Type' in df.columns else None
    if target_column:
        print(f"\n🎯 Целевая переменная: '{target_column}'")
        print("📊 Распределение:")
        target_distribution = df[target_column].value_counts()
        for value, count in target_distribution.items():
            percentage = (count / len(df)) * 100
            print(f"   - {value}: {count} ({percentage:.2f}%)")
    else:
        print(f"\n⚠ Столбец 'Scan_Type' не найден!")
        print("   Доступные колонки:", df.columns.tolist())

    return df, numeric_columns, categorical_columns, target_column