# Параметры проекта
DATA_FILES = [
    "data/AI_Network_logs.csv",
    "data/WB_Time_Series_Network_logs.csv"
]
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Параметры кластеризации
MAX_CLUSTERS = 10
CLUSTERING_METRICS = ['euclidean', 'manhattan', 'chebyshev']

# Настройки визуализации
PLOT_STYLE = "seaborn-v0_8"
FIGURE_SIZE = (12, 8)
COLOR_PALETTE = "viridis"

# Настройки датасета
POSSIBLE_TARGET_COLUMNS = ['label', 'type', 'attack', 'class', 'target', 'category', 'Label', 'Type', 'Class']