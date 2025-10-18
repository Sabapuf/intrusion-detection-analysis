import pandas as pd
import numpy as np
import os
from config.params import DATA_FILES, POSSIBLE_TARGET_COLUMNS


def load_data():
    """
    Загрузка и объединение данных из нескольких файлов
    """
    print("Загрузка данных из файлов...")

    all_data = []

    for file_path in DATA_FILES:
        if not os.path.exists(file_path):
            print(f"Файл {file_path} не найден!")
            continue

        try:
            print(f"Загрузка {file_path}...")

            # Пробуем разные разделители
            for separator in [',', ';', '\t']:
                try:
                    df = pd.read_csv(file_path, sep=separator, encoding='utf-8')
                    if df.shape[1] > 1:
                        print(f"  Успешно загружено с разделителем: '{separator}', размер: {df.shape}")
                        break
                except:
                    try:
                        # Пробуем другую кодировку
                        df = pd.read_csv(file_path, sep=separator, encoding='latin-1')
                        if df.shape[1] > 1:
                            print(
                                f"  Успешно загружено с разделителем: '{separator}' и кодировкой latin-1, размер: {df.shape}")
                            break
                    except:
                        continue
            else:
                # Если ни один разделитель не подошел
                df = pd.read_csv(file_path, encoding='utf-8')

            # Добавляем информацию о источнике данных
            df['data_source'] = os.path.basename(file_path)
            all_data.append(df)
            print(f"  Успешно загружено: {len(df)} строк, {len(df.columns)} столбцов")

        except Exception as e:
            print(f"  Ошибка при загрузке {file_path}: {e}")

    if not all_data:
        raise ValueError("Не удалось загрузить ни один файл!")

    # Объединяем все данные
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"\nОбъединенный датасет: {combined_df.shape[0]} строк, {combined_df.shape[1]} столбцов")

    return combined_df


def explore_data(df):
    """
    Детальное исследование данных
    """
    print("\n" + "=" * 50)
    print("ДЕТАЛЬНЫЙ АНАЛИЗ ДАННЫХ")
    print("=" * 50)

    print(f"Общий размер данных: {df.shape}")
    print(f"\nИсточники данных:")
    print(df['data_source'].value_counts())

    # Анализ числовых признаков
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    print(f"\nЧисловые признаки ({len(numeric_columns)}):")
    for col in numeric_columns:
        print(f"  {col}: {df[col].dtype}")

    # Анализ категориальных признаков
    categorical_columns = df.select_dtypes(include=['object']).columns
    categorical_columns = [col for col in categorical_columns if col != 'data_source']
    print(f"\nКатегориальные признаки ({len(categorical_columns)}):")
    for col in categorical_columns:
        unique_vals = df[col].nunique()
        print(f"  {col}: {unique_vals} уникальных значений")
        if unique_vals <= 10:  # Показываем значения только если их немного
            print(f"    Значения: {df[col].unique()}")

    # Поиск целевой переменной
    target_column = None
    for possible_target in POSSIBLE_TARGET_COLUMNS:
        if possible_target in df.columns:
            target_column = possible_target
            break

    if target_column:
        print(f"\nНайдена целевая переменная: '{target_column}'")
        print("Распределение:")
        target_distribution = df[target_column].value_counts()
        for value, count in target_distribution.items():
            percentage = (count / len(df)) * 100
            print(f"  {value}: {count} ({percentage:.2f}%)")
    else:
        print(f"\nЦелевая переменная не найдена! Доступные колонки:")
        print(f"  {list(df.columns)}")
        # Используем первую категориальную колонку как целевую для демонстрации
        if len(categorical_columns) > 0:
            target_column = categorical_columns[0]
            print(f"  Будет использована '{target_column}' как целевая переменная")

    return df, numeric_columns, categorical_columns, target_column