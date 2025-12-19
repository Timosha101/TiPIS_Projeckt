# crypto_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
warnings.filterwarnings('ignore')

# Машинное обучение
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor

# Глубокое обучение
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

# Загрузка данных
def load_crypto_data(filepath='data/Crypto_historical_data.csv'):
    """Загрузка и предварительная обработка данных"""
    try:
        print(f"Загрузка данных из: {filepath}")
        
        # Проверяем существует ли файл
        if not os.path.exists(filepath):
            print(f"Файл не найден: {filepath}")
            print("Создание тестовых данных...")
            return create_sample_data()
        
        df = pd.read_csv(filepath)
        
        # Преобразование даты
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
        elif 'date' in df.columns:
            df.rename(columns={'date': 'Date'}, inplace=True)
            df['Date'] = pd.to_datetime(df['Date'])
        else:
            # Если нет колонки с датой, создаем искусственную
            print("Колонка с датой не найдена. Создаем искусственную...")
            df['Date'] = pd.date_range(start='2020-01-01', periods=len(df), freq='D')
        
        # Проверка наличия колонки 'Cryptocurrency'
        if 'Cryptocurrency' not in df.columns:
            # Если нет колонки Cryptocurrency, проверяем альтернативные названия
            crypto_cols = [col for col in df.columns if 'crypto' in col.lower() or 'coin' in col.lower() or 'symbol' in col.lower()]
            
            if crypto_cols:
                # Переименовываем существующую колонку
                df.rename(columns={crypto_cols[0]: 'Cryptocurrency'}, inplace=True)
                print(f"Переименована колонка '{crypto_cols[0]}' в 'Cryptocurrency'")
            else:
                # Если нет колонки с криптовалютой, создаем заглушку
                print("Колонка 'Cryptocurrency' не найдена. Создаем заглушку...")
                df['Cryptocurrency'] = 'Bitcoin'
        
        # Стандартизация названий колонок цен
        column_mapping = {
            'open': 'Open',
            'high': 'High', 
            'low': 'Low',
            'close': 'Close',
            'volume': 'Volume',
            'adj close': 'Adj Close',
            'price': 'Close'
        }
        
        for old_name, new_name in column_mapping.items():
            if old_name in df.columns.str.lower():
                df.rename(columns={old_name: new_name}, inplace=True)
                print(f"Переименована колонка '{old_name}' в '{new_name}'")
        
        # Проверяем обязательные колонки
        required_columns = ['Open', 'High', 'Low', 'Close']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            print(f"Внимание: Отсутствуют обязательные колонки: {missing_columns}")
            # Пытаемся создать недостающие колонки
            if 'Close' not in df.columns:
                # Если есть колонка с ценой под другим именем
                price_cols = [col for col in df.columns if 'price' in col.lower() or 'value' in col.lower()]
                if price_cols:
                    df['Close'] = df[price_cols[0]]
                    print(f"Используем '{price_cols[0]}' как 'Close'")
            
            # Для Open, High, Low используем Close если их нет
            for col in ['Open', 'High', 'Low']:
                if col not in df.columns:
                    df[col] = df['Close'] * np.random.uniform(0.98, 1.02, len(df))
                    print(f"Создана колонка '{col}' на основе 'Close'")
        
        # Сортировка данных
        sort_columns = ['Cryptocurrency', 'Date'] if 'Cryptocurrency' in df.columns else ['Date']
        df.sort_values(sort_columns, inplace=True)
        df.reset_index(drop=True, inplace=True)
        
        # Проверка пропущенных значений
        print("\n" + "="*50)
        print("ИНФОРМАЦИЯ О ДАННЫХ:")
        print("="*50)
        print(df.info())
        print(f"\nРазмер датасета: {df.shape}")
        print(f"Количество криптовалют: {df['Cryptocurrency'].nunique() if 'Cryptocurrency' in df.columns else 1}")
        print(f"Диапазон дат: {df['Date'].min()} до {df['Date'].max()}")
        
        # Показать уникальные криптовалюты
        if 'Cryptocurrency' in df.columns:
            print(f"\nУникальные криптовалюты: {df['Cryptocurrency'].unique()}")
        
        print("\nПервые 5 строк данных:")
        print(df.head())
        print("\nПоследние 5 строк данных:")
        print(df.tail())
        
        print("\nСтатистика по числовым колонкам:")
        print(df.describe())
        
        return df
    
    except Exception as e:
        print(f"Ошибка при загрузке данных: {e}")
        print("Создание тестовых данных...")
        return create_sample_data()

def create_sample_data():
    """Создание тестовых данных для демонстрации"""
    print("Создание тестовых данных Bitcoin...")
    dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')
    n_days = len(dates)
    
    # Создание случайных цен с трендом
    np.random.seed(42)
    base_price = 30000
    # Создаем тренд + шум
    trend = np.linspace(0, 2, n_days)  # Восходящий тренд
    noise = np.random.normal(0, 0.02, n_days)
    returns = 0.0005 + 0.001 * trend + noise  # Средний дневной возврат ~0.15%
    
    # Генерируем цены
    log_prices = np.log(base_price) + np.cumsum(returns)
    prices = np.exp(log_prices)
    
    # Создаем Open, High, Low на основе Close
    df = pd.DataFrame({
        'Date': dates,
        'Open': prices * (1 + np.random.normal(0, 0.005, n_days)),
        'High': prices * (1 + np.random.uniform(0.01, 0.03, n_days)),
        'Low': prices * (1 - np.random.uniform(0.01, 0.03, n_days)),
        'Close': prices,
        'Volume': np.random.lognormal(21, 0.5, n_days),  # Логнормальное распределение для объема
        'Cryptocurrency': 'Bitcoin'
    })
    
    # Гарантируем что High >= Open, Close и Low <= Open, Close
    df['High'] = df[['Open', 'Close', 'High']].max(axis=1) * 1.01
    df['Low'] = df[['Open', 'Close', 'Low']].min(axis=1) * 0.99
    
    print(f"Создан тестовый датасет Bitcoin с {len(df)} записями")
    return df

def analyze_and_prepare_data(df, crypto_name='Bitcoin'):
    """Анализ и подготовка данных для конкретной криптовалюты"""
    
    print(f"\n{'='*50}")
    print(f"АНАЛИЗ ДАННЫХ ДЛЯ {crypto_name.upper()}")
    print(f"{'='*50}")
    
    # Если есть колонка Cryptocurrency, фильтруем по ней
    if 'Cryptocurrency' in df.columns:
        crypto_df = df[df['Cryptocurrency'] == crypto_name].copy()
        print(f"Отфильтровано данных для {crypto_name}: {len(crypto_df)} записей")
    else:
        # Иначе используем все данные
        crypto_df = df.copy()
        crypto_df['Cryptocurrency'] = crypto_name
        print(f"Используем все данные как {crypto_name}: {len(crypto_df)} записей")
    
    # Проверка пропущенных значений
    print(f"\nПропущенные значения:")
    missing_info = crypto_df.isnull().sum()
    print(missing_info[missing_info > 0])
    
    if missing_info.sum() > 0:
        print(f"\nВсего пропущенных значений: {missing_info.sum()}")
    
    # Заполнение пропусков (если есть)
    numeric_cols = crypto_df.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols:
        if crypto_df[col].isnull().sum() > 0:
            crypto_df[col].fillna(method='ffill', inplace=True)
            crypto_df[col].fillna(method='bfill', inplace=True)
            print(f"Заполнены пропуски в колонке {col}")
    
    # Заполнение Volume если все значения нулевые или отсутствуют
    if 'Volume' in crypto_df.columns:
        if crypto_df['Volume'].isnull().all() or (crypto_df['Volume'] == 0).all():
            print("Volume содержит только нули или пропуски. Создаем искусственные значения...")
            crypto_df['Volume'] = np.random.lognormal(21, 0.5, len(crypto_df))
    
    # Создание временных признаков
    print("\nСоздание временных признаков...")
    crypto_df['Year'] = crypto_df['Date'].dt.year
    crypto_df['Month'] = crypto_df['Date'].dt.month
    crypto_df['Day'] = crypto_df['Date'].dt.day
    crypto_df['Day_of_week'] = crypto_df['Date'].dt.dayofweek
    crypto_df['Quarter'] = crypto_df['Date'].dt.quarter
    crypto_df['Day_of_year'] = crypto_df['Date'].dt.dayofyear
    crypto_df['Week_of_year'] = crypto_df['Date'].dt.isocalendar().week
    
    # Технические индикаторы
    print("Расчет технических индикаторов...")
    
    # Простые скользящие средние
    crypto_df['SMA_7'] = crypto_df['Close'].rolling(window=7, min_periods=1).mean()
    crypto_df['SMA_30'] = crypto_df['Close'].rolling(window=30, min_periods=1).mean()
    crypto_df['SMA_50'] = crypto_df['Close'].rolling(window=50, min_periods=1).mean()
    
    # Экспоненциальные скользящие средние
    crypto_df['EMA_12'] = crypto_df['Close'].ewm(span=12, adjust=False).mean()
    crypto_df['EMA_26'] = crypto_df['Close'].ewm(span=26, adjust=False).mean()
    crypto_df['EMA_50'] = crypto_df['Close'].ewm(span=50, adjust=False).mean()
    
    # MACD
    crypto_df['MACD'] = crypto_df['EMA_12'] - crypto_df['EMA_26']
    crypto_df['MACD_signal'] = crypto_df['MACD'].ewm(span=9, adjust=False).mean()
    crypto_df['MACD_histogram'] = crypto_df['MACD'] - crypto_df['MACD_signal']
    
    # RSI
    delta = crypto_df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
    rs = gain / loss
    crypto_df['RSI'] = 100 - (100 / (1 + rs))
    
    # Волатильность
    crypto_df['Volatility_7'] = crypto_df['Close'].rolling(window=7, min_periods=1).std()
    crypto_df['Volatility_30'] = crypto_df['Close'].rolling(window=30, min_periods=1).std()
    
    # Процентные изменения
    crypto_df['Returns'] = crypto_df['Close'].pct_change()
    crypto_df['Log_Returns'] = np.log(crypto_df['Close'] / crypto_df['Close'].shift(1))
    
    # Целевая переменная - цена на следующий день
    crypto_df['Target'] = crypto_df['Close'].shift(-1)
    
    # Дополнительные целевые переменные
    crypto_df['Target_5days'] = crypto_df['Close'].shift(-5)
    crypto_df['Target_Return'] = (crypto_df['Target'] - crypto_df['Close']) / crypto_df['Close']
    
    # Удаление строк с NaN после создания индикаторов
    initial_len = len(crypto_df)
    crypto_df.dropna(inplace=True)
    final_len = len(crypto_df)
    
    print(f"\nУдалено {initial_len - final_len} строк с NaN значениями")
    print(f"Итоговый размер датасета: {final_len}")
    
    # Визуализация данных
    visualize_crypto_data(crypto_df, crypto_name)
    
    return crypto_df

def visualize_crypto_data(crypto_df, crypto_name):
    """Визуализация данных криптовалюты"""
    
    print(f"\nВизуализация данных {crypto_name}...")
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    fig.suptitle(f'Анализ данных {crypto_name}', fontsize=16, fontweight='bold')
    
    # 1. Цена закрытия
    axes[0, 0].plot(crypto_df['Date'], crypto_df['Close'], linewidth=1)
    axes[0, 0].set_title('Цена закрытия (Close)')
    axes[0, 0].set_xlabel('Дата')
    axes[0, 0].set_ylabel('Цена (USD)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Объем торгов
    axes[0, 1].bar(crypto_df['Date'], crypto_df['Volume'], alpha=0.6, width=1)
    axes[0, 1].set_title('Объем торгов (Volume)')
    axes[0, 1].set_xlabel('Дата')
    axes[0, 1].set_ylabel('Объем')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Скользящие средние
    axes[1, 0].plot(crypto_df['Date'], crypto_df['Close'], label='Close', linewidth=1, alpha=0.7)
    axes[1, 0].plot(crypto_df['Date'], crypto_df['SMA_7'], label='SMA 7', linewidth=1)
    axes[1, 0].plot(crypto_df['Date'], crypto_df['SMA_30'], label='SMA 30', linewidth=1)
    axes[1, 0].plot(crypto_df['Date'], crypto_df['EMA_12'], label='EMA 12', linewidth=1, linestyle='--')
    axes[1, 0].set_title('Цена и скользящие средние')
    axes[1, 0].set_xlabel('Дата')
    axes[1, 0].set_ylabel('Цена (USD)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. MACD
    axes[1, 1].plot(crypto_df['Date'], crypto_df['MACD'], label='MACD', linewidth=1)
    axes[1, 1].plot(crypto_df['Date'], crypto_df['MACD_signal'], label='Signal', linewidth=1)
    axes[1, 1].bar(crypto_df['Date'], crypto_df['MACD_histogram'], label='Histogram', alpha=0.3)
    axes[1, 1].set_title('MACD Индикатор')
    axes[1, 1].set_xlabel('Дата')
    axes[1, 1].set_ylabel('Значение')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 5. RSI
    axes[2, 0].plot(crypto_df['Date'], crypto_df['RSI'], linewidth=1)
    axes[2, 0].axhline(y=70, color='r', linestyle='--', alpha=0.5, label='Перекупленность (70)')
    axes[2, 0].axhline(y=30, color='g', linestyle='--', alpha=0.5, label='Перепроданность (30)')
    axes[2, 0].axhline(y=50, color='gray', linestyle='-', alpha=0.3)
    axes[2, 0].set_title('RSI Индикатор')
    axes[2, 0].set_xlabel('Дата')
    axes[2, 0].set_ylabel('RSI')
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 0].set_ylim([0, 100])
    
    # 6. Распределение дневных доходностей
    axes[2, 1].hist(crypto_df['Returns'].dropna(), bins=50, alpha=0.7, edgecolor='black')
    axes[2, 1].axvline(x=crypto_df['Returns'].mean(), color='r', linestyle='--', label=f'Среднее: {crypto_df["Returns"].mean():.4f}')
    axes[2, 1].set_title('Распределение дневных доходностей')
    axes[2, 1].set_xlabel('Доходность')
    axes[2, 1].set_ylabel('Частота')
    axes[2, 1].legend()
    axes[2, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'crypto_analysis_{crypto_name}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Корреляционная матрица
    numeric_cols = crypto_df.select_dtypes(include=[np.number]).columns
    correlation_matrix = crypto_df[numeric_cols].corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', center=0, 
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title(f'Корреляционная матрица - {crypto_name}', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'correlation_matrix_{crypto_name}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Показать топ корреляций с целевой переменной
    if 'Target' in correlation_matrix.columns:
        target_corr = correlation_matrix['Target'].sort_values(ascending=False)
        print("\nТоп 10 признаков по корреляции с целевой переменной (Target):")
        print(target_corr.head(10))
    
    return crypto_df

def prepare_features_for_modeling(crypto_df, test_size=0.2, validation_size=0.1):
    """Подготовка признаков для моделей машинного обучения"""
    
    print(f"\n{'='*50}")
    print("ПОДГОТОВКА ПРИЗНАКОВ ДЛЯ МОДЕЛИРОВАНИЯ")
    print(f"{'='*50}")
    
    # Выбор признаков
    feature_columns = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'SMA_7', 'SMA_30', 'SMA_50', 'EMA_12', 'EMA_26', 'EMA_50',
        'MACD', 'MACD_signal', 'MACD_histogram', 'RSI',
        'Volatility_7', 'Volatility_30', 'Returns', 'Log_Returns',
        'Year', 'Month', 'Day', 'Day_of_week', 'Quarter', 
        'Day_of_year', 'Week_of_year'
    ]
    
    # Оставляем только существующие колонки
    available_columns = [col for col in feature_columns if col in crypto_df.columns]
    missing_columns = set(feature_columns) - set(available_columns)
    
    if missing_columns:
        print(f"Отсутствующие колонки будут пропущены: {missing_columns}")
    
    print(f"Используем {len(available_columns)} признаков:")
    print(available_columns)
    
    X = crypto_df[available_columns].values
    y = crypto_df['Target'].values
    
    print(f"\nРазмер X: {X.shape}, Размер y: {y.shape}")
    
    # Разбиение данных с сохранением временного порядка
    n_samples = len(X)
    n_train = int(n_samples * (1 - test_size - validation_size))
    n_val = int(n_samples * validation_size)
    
    X_train = X[:n_train]
    y_train = y[:n_train]
    
    X_val = X[n_train:n_train + n_val]
    y_val = y[n_train:n_train + n_val]
    
    X_test = X[n_train + n_val:]
    y_test = y[n_train + n_val:]
    
    print(f"\nРазбиение данных:")
    print(f"Обучающая выборка: {len(X_train)} ({len(X_train)/n_samples:.1%})")
    print(f"Валидационная выборка: {len(X_val)} ({len(X_val)/n_samples:.1%})")
    print(f"Тестовая выборка: {len(X_test)} ({len(X_test)/n_samples:.1%})")
    
    # Масштабирование признаков
    print("\nМасштабирование признаков...")
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)
    
    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
    
    print(f"Размеры масштабированных данных:")
    print(f"Обучающая выборка: {X_train_scaled.shape}")
    print(f"Валидационная выборка: {X_val_scaled.shape}")
    print(f"Тестовая выборка: {X_test_scaled.shape}")
    
    return (X_train_scaled, y_train_scaled, 
            X_val_scaled, y_val_scaled, 
            X_test_scaled, y_test,
            scaler_y, available_columns)

def train_ml_models(X_train, y_train, X_val, y_val):
    """Обучение нескольких традиционных моделей ML"""
    
    print(f"\n{'='*50}")
    print("ОБУЧЕНИЕ МОДЕЛЕЙ МАШИННОГО ОБУЧЕНИЯ")
    print(f"{'='*50}")
    
    models = {}
    results = {}
    
    # 1. Random Forest
    print("\n1. Обучение Random Forest...")
    rf_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    rf_model.fit(X_train, y_train)
    models['RandomForest'] = rf_model
    
    # 2. Gradient Boosting
    print("\n2. Обучение Gradient Boosting...")
    gb_model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        min_samples_split=5,
        min_samples_leaf=2,
        subsample=0.8,
        random_state=42,
        verbose=0
    )
    gb_model.fit(X_train, y_train)
    models['GradientBoosting'] = gb_model
    
    # 3. XGBoost
    print("\n3. Обучение XGBoost...")
    xgb_model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
    xgb_model.fit(X_train, y_train)
    models['XGBoost'] = xgb_model
    
    # Оценка моделей на валидационной выборке
    print(f"\n{'='*50}")
    print("ОЦЕНКА МОДЕЛЕЙ НА ВАЛИДАЦИОННОЙ ВЫБОРКЕ")
    print(f"{'='*50}")
    
    for name, model in models.items():
        y_pred_val = model.predict(X_val)
        
        mse = mean_squared_error(y_val, y_pred_val)
        mae = mean_absolute_error(y_val, y_pred_val)
        r2 = r2_score(y_val, y_pred_val)
        
        results[name] = {
            'model': model,
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'predictions': y_pred_val
        }
        
        print(f"\n{name} результаты:")
        print(f"  MSE: {mse:.6f}")
        print(f"  MAE: {mae:.6f}")
        print(f"  R² Score: {r2:.6f}")
    
    # Визуализация результатов ML моделей
    visualize_ml_results(results, y_val)
    
    return models, results

def visualize_ml_results(results, y_val):
    """Визуализация результатов ML моделей"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Сравнение ML моделей на валидационной выборке', fontsize=16)
    
    # 1. Сравнение предсказаний
    ax = axes[0, 0]
    sample_size = min(100, len(y_val))
    indices = np.arange(sample_size)
    
    ax.plot(indices, y_val[:sample_size], label='Фактические', linewidth=2, alpha=0.8)
    
    colors = ['red', 'green', 'blue']
    for idx, (name, result) in enumerate(results.items()):
        ax.plot(indices, result['predictions'][:sample_size], 
                label=name, linewidth=1.5, alpha=0.7, color=colors[idx])
    
    ax.set_xlabel('Временные точки')
    ax.set_ylabel('Цена (стандартизованная)')
    ax.set_title('Предсказания vs Фактические значения')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Сравнение R²
    ax = axes[0, 1]
    models = list(results.keys())
    r2_scores = [results[m]['r2'] for m in models]
    
    bars = ax.bar(models, r2_scores, color=['red', 'green', 'blue'], alpha=0.7)
    ax.set_xlabel('Модели')
    ax.set_ylabel('R² Score')
    ax.set_title('Сравнение R² Score')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Добавление значений на столбцы
    for bar, score in zip(bars, r2_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.4f}', ha='center', va='bottom')
    
    # 3. Сравнение MSE
    ax = axes[1, 0]
    mse_scores = [results[m]['mse'] for m in models]
    
    bars = ax.bar(models, mse_scores, color=['red', 'green', 'blue'], alpha=0.7)
    ax.set_xlabel('Модели')
    ax.set_ylabel('MSE')
    ax.set_title('Сравнение MSE')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. Сравнение MAE
    ax = axes[1, 1]
    mae_scores = [results[m]['mae'] for m in models]
    
    bars = ax.bar(models, mae_scores, color=['red', 'green', 'blue'], alpha=0.7)
    ax.set_xlabel('Модели')
    ax.set_ylabel('MAE')
    ax.set_title('Сравнение MAE')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('ml_models_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_lstm_model(input_shape):
    """Создание LSTM модели для прогнозирования временных рядов"""
    
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape, 
             kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        Dropout(0.3),
        LSTM(64, return_sequences=True, 
             kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        Dropout(0.3),
        LSTM(32, return_sequences=False,
             kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        Dropout(0.3),
        Dense(32, activation='relu',
              kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae', 'mse']
    )
    
    model.summary()
    
    return model

def create_sequences(data, targets, seq_length=30):
    """Создание последовательностей для LSTM"""
    X_seq, y_seq = [], []
    
    for i in range(len(data) - seq_length):
        X_seq.append(data[i:i+seq_length])
        y_seq.append(targets[i+seq_length])
    
    return np.array(X_seq), np.array(y_seq)

def create_cnn_lstm_model(input_shape):
    """Создание гибридной CNN-LSTM модели"""
    
    inputs = Input(shape=input_shape)
    
    # CNN слои для извлечения признаков
    x = Conv1D(filters=64, kernel_size=3, activation='relu', 
               padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.001))(inputs)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.2)(x)
    
    x = Conv1D(filters=32, kernel_size=3, activation='relu', 
               padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.2)(x)
    
    # LSTM слои для временных зависимостей
    x = LSTM(64, return_sequences=True, 
             kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = Dropout(0.3)(x)
    
    x = LSTM(32, return_sequences=False,
             kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = Dropout(0.3)(x)
    
    # Полносвязные слои
    x = Dense(32, activation='relu',
              kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = Dropout(0.2)(x)
    
    x = Dense(16, activation='relu')(x)
    outputs = Dense(1)(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae', 'mse']
    )
    
    model.summary()
    
    return model

def train_deep_learning_models(X_train_seq, y_train_seq, X_val_seq, y_val_seq, 
                               input_shape, epochs=100):
    """Обучение глубоких моделей обучения"""
    
    print(f"\n{'='*50}")
    print("ОБУЧЕНИЕ ГЛУБОКИХ МОДЕЛЕЙ ОБУЧЕНИЯ")
    print(f"{'='*50}")
    
    # Создание каталогов для сохранения моделей
    os.makedirs('models', exist_ok=True)
    
    # Callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=20,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10,
        min_lr=1e-6,
        verbose=1
    )
    
    # 1. LSTM модель
    print("\n1. Обучение LSTM модели...")
    lstm_checkpoint = ModelCheckpoint(
        'models/best_lstm_model.h5',
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
    
    lstm_model = create_lstm_model(input_shape)
    
    lstm_history = lstm_model.fit(
        X_train_seq, y_train_seq,
        validation_data=(X_val_seq, y_val_seq),
        epochs=epochs,
        batch_size=32,
        callbacks=[early_stopping, reduce_lr, lstm_checkpoint],
        verbose=1
    )
    
    # 2. CNN-LSTM модель
    print("\n2. Обучение CNN-LSTM модели...")
    cnn_lstm_checkpoint = ModelCheckpoint(
        'models/best_cnn_lstm_model.h5',
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
    
    cnn_lstm_model = create_cnn_lstm_model(input_shape)
    
    cnn_lstm_history = cnn_lstm_model.fit(
        X_train_seq, y_train_seq,
        validation_data=(X_val_seq, y_val_seq),
        epochs=epochs,
        batch_size=32,
        callbacks=[early_stopping, reduce_lr, cnn_lstm_checkpoint],
        verbose=1
    )
    
    # Оценка моделей
    print(f"\n{'='*50}")
    print("ОЦЕНКА ГЛУБОКИХ МОДЕЛЕЙ")
    print(f"{'='*50}")
    
    # LSTM оценка
    lstm_pred_val = lstm_model.predict(X_val_seq)
    lstm_mse = mean_squared_error(y_val_seq, lstm_pred_val)
    lstm_mae = mean_absolute_error(y_val_seq, lstm_pred_val)
    lstm_r2 = r2_score(y_val_seq, lstm_pred_val)
    
    print(f"\nLSTM результаты:")
    print(f"  MSE: {lstm_mse:.6f}")
    print(f"  MAE: {lstm_mae:.6f}")
    print(f"  R² Score: {lstm_r2:.6f}")
    
    # CNN-LSTM оценка
    cnn_lstm_pred_val = cnn_lstm_model.predict(X_val_seq)
    cnn_lstm_mse = mean_squared_error(y_val_seq, cnn_lstm_pred_val)
    cnn_lstm_mae = mean_absolute_error(y_val_seq, cnn_lstm_pred_val)
    cnn_lstm_r2 = r2_score(y_val_seq, cnn_lstm_pred_val)
    
    print(f"\nCNN-LSTM результаты:")
    print(f"  MSE: {cnn_lstm_mse:.6f}")
    print(f"  MAE: {cnn_lstm_mae:.6f}")
    print(f"  R² Score: {cnn_lstm_r2:.6f}")
    
    # Визуализация истории обучения
    visualize_training_history(lstm_history, cnn_lstm_history)
    
    return (lstm_model, lstm_history, (lstm_mse, lstm_mae, lstm_r2),
            cnn_lstm_model, cnn_lstm_history, (cnn_lstm_mse, cnn_lstm_mae, cnn_lstm_r2))

def visualize_training_history(lstm_history, cnn_lstm_history):
    """Визуализация истории обучения глубоких моделей"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('История обучения глубоких моделей', fontsize=16)
    
    # LSTM Loss
    ax = axes[0, 0]
    ax.plot(lstm_history.history['loss'], label='Обучающая', linewidth=2)
    ax.plot(lstm_history.history['val_loss'], label='Валидационная', linewidth=2)
    ax.set_xlabel('Эпоха')
    ax.set_ylabel('Loss (MSE)')
    ax.set_title('LSTM: Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # LSTM MAE
    ax = axes[0, 1]
    if 'mae' in lstm_history.history:
        ax.plot(lstm_history.history['mae'], label='Обучающая', linewidth=2)
        ax.plot(lstm_history.history['val_mae'], label='Валидационная', linewidth=2)
    ax.set_xlabel('Эпоха')
    ax.set_ylabel('MAE')
    ax.set_title('LSTM: MAE')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # CNN-LSTM Loss
    ax = axes[1, 0]
    ax.plot(cnn_lstm_history.history['loss'], label='Обучающая', linewidth=2)
    ax.plot(cnn_lstm_history.history['val_loss'], label='Валидационная', linewidth=2)
    ax.set_xlabel('Эпоха')
    ax.set_ylabel('Loss (MSE)')
    ax.set_title('CNN-LSTM: Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # CNN-LSTM MAE
    ax = axes[1, 1]
    if 'mae' in cnn_lstm_history.history:
        ax.plot(cnn_lstm_history.history['mae'], label='Обучающая', linewidth=2)
        ax.plot(cnn_lstm_history.history['val_mae'], label='Валидационная', linewidth=2)
    ax.set_xlabel('Эпоха')
    ax.set_ylabel('MAE')
    ax.set_title('CNN-LSTM: MAE')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('deep_models_training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def compare_all_models(ml_results, lstm_results, cnn_lstm_results):
    """Сравнение всех моделей и выбор лучшей"""
    
    print(f"\n{'='*50}")
    print("СРАВНЕНИЕ ВСЕХ МОДЕЛЕЙ")
    print(f"{'='*50}")
    
    # Сбор всех результатов
    all_results = {}
    
    # ML модели
    for name, result in ml_results.items():
        all_results[name] = {
            'mse': result['mse'],
            'mae': result['mae'],
            'r2': result['r2'],
            'type': 'ML'
        }
    
    # LSTM модель
    all_results['LSTM'] = {
        'mse': lstm_results[0],
        'mae': lstm_results[1],
        'r2': lstm_results[2],
        'type': 'Deep Learning'
    }
    
    # CNN-LSTM модель
    all_results['CNN-LSTM'] = {
        'mse': cnn_lstm_results[0],
        'mae': cnn_lstm_results[1],
        'r2': cnn_lstm_results[2],
        'type': 'Deep Learning'
    }
    
    # Создание DataFrame для сравнения
    comparison_df = pd.DataFrame({
        'Model': list(all_results.keys()),
        'Type': [all_results[m]['type'] for m in all_results.keys()],
        'MSE': [all_results[m]['mse'] for m in all_results.keys()],
        'MAE': [all_results[m]['mae'] for m in all_results.keys()],
        'R2': [all_results[m]['r2'] for m in all_results.keys()]
    }).sort_values('R2', ascending=False)
    
    print("\nСравнение моделей (отсортировано по R²):")
    print(comparison_df.to_string(index=False))
    
    # Визуализация сравнения
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Сравнение R²
    ax = axes[0, 0]
    models = comparison_df['Model']
    r2_scores = comparison_df['R2']
    colors = ['red' if t == 'ML' else 'blue' for t in comparison_df['Type']]
    
    bars = ax.bar(models, r2_scores, color=colors, alpha=0.7)
    ax.set_title('Сравнение R² Score')
    ax.set_ylabel('R² Score')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Добавление значений
    for bar, score in zip(bars, r2_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.4f}', ha='center', va='bottom', fontsize=9)
    
    # 2. Сравнение MSE
    ax = axes[0, 1]
    mse_scores = comparison_df['MSE']
    bars = ax.bar(models, mse_scores, color=colors, alpha=0.7)
    ax.set_title('Сравнение MSE')
    ax.set_ylabel('MSE')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 3. Сравнение MAE
    ax = axes[1, 0]
    mae_scores = comparison_df['MAE']
    bars = ax.bar(models, mae_scores, color=colors, alpha=0.7)
    ax.set_title('Сравнение MAE')
    ax.set_ylabel('MAE')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. Легенда по типам моделей
    ax = axes[1, 1]
    ax.axis('off')
    
    # Создание легенды
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', alpha=0.7, label='ML Модели'),
        Patch(facecolor='blue', alpha=0.7, label='Deep Learning Модели')
    ]
    
    ax.legend(handles=legend_elements, loc='center', fontsize=12)
    
    # Вывод лучшей модели
    best_model_row = comparison_df.iloc[0]
    best_model_name = best_model_row['Model']
    best_model_score = best_model_row['R2']
    best_model_type = best_model_row['Type']
    
    ax.text(0.5, 0.3, f'ЛУЧШАЯ МОДЕЛЬ:\n{best_model_name}\n\n' +
            f'Тип: {best_model_type}\n' +
            f'R² Score: {best_model_score:.4f}',
            transform=ax.transAxes, ha='center', va='center',
            fontsize=14, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('all_models_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Выбор лучшей модели по R² Score
    print(f"\n{'='*50}")
    print(f"ЛУЧШАЯ МОДЕЛЬ: {best_model_name}")
    print(f"Тип: {best_model_type}")
    print(f"R² Score: {best_model_score:.4f}")
    print(f"{'='*50}")
    
    return best_model_name, comparison_df

def test_best_model(best_model_name, ml_models, ml_results, 
                   lstm_model, cnn_lstm_model,
                   X_test_seq, y_test_seq, X_test, y_test, 
                   scaler_y, seq_length=30):
    """Тестирование лучшей модели на тестовой выборке"""
    
    print(f"\n{'='*50}")
    print(f"ТЕСТИРОВАНИЕ ЛУЧШЕЙ МОДЕЛИ: {best_model_name}")
    print(f"{'='*50}")
    
    if best_model_name in ['LSTM', 'CNN-LSTM']:
        # Для LSTM моделей
        if best_model_name == 'LSTM':
            model = lstm_model
            predictions = model.predict(X_test_seq)
            y_test_seq_original = scaler_y.inverse_transform(y_test_seq.reshape(-1, 1)).flatten()
        else:
            model = cnn_lstm_model
            predictions = model.predict(X_test_seq)
            y_test_seq_original = scaler_y.inverse_transform(y_test_seq.reshape(-1, 1)).flatten()
        
        # Преобразование обратно к оригинальному масштабу
        predictions_original = scaler_y.inverse_transform(predictions.reshape(-1, 1)).flatten()
        
    else:
        # Для традиционных ML моделей
        model = ml_models[best_model_name]
        predictions_scaled = model.predict(X_test)
        
        # Преобразование обратно к оригинальному масштабу
        predictions_original = scaler_y.inverse_transform(
            predictions_scaled.reshape(-1, 1)
        ).flatten()
        y_test_seq_original = scaler_y.inverse_transform(
            y_test.reshape(-1, 1)
        ).flatten()
    
    # Расчет метрик
    mse_test = mean_squared_error(y_test_seq_original, predictions_original)
    mae_test = mean_absolute_error(y_test_seq_original, predictions_original)
    r2_test = r2_score(y_test_seq_original, predictions_original)
    
    print(f"\nРезультаты на тестовой выборке:")
    print(f"  MSE: {mse_test:.4f}")
    print(f"  MAE: {mae_test:.4f}")
    print(f"  R² Score: {r2_test:.4f}")
    
    # Дополнительные метрики
    mape_test = np.mean(np.abs((y_test_seq_original - predictions_original) / y_test_seq_original)) * 100
    print(f"  MAPE: {mape_test:.2f}%")
    
    # Визуализация предсказаний
    plt.figure(figsize=(14, 8))
    
    # Полный график
    plt.subplot(2, 1, 1)
    plt.plot(y_test_seq_original, label='Фактические значения', alpha=0.8, linewidth=1)
    plt.plot(predictions_original, label='Предсказания', alpha=0.7, linewidth=1)
    plt.title(f'Предсказания vs Фактические значения ({best_model_name}) - Полный тестовый набор')
    plt.xlabel('Временные точки')
    plt.ylabel('Цена (USD)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Увеличенный участок (первые 100 точек)
    plt.subplot(2, 1, 2)
    sample_size = min(100, len(y_test_seq_original))
    plt.plot(y_test_seq_original[:sample_size], label='Фактические значения', 
             alpha=0.8, linewidth=2, marker='o', markersize=3)
    plt.plot(predictions_original[:sample_size], label='Предсказания', 
             alpha=0.7, linewidth=2, marker='s', markersize=3)
    plt.title(f'Предсказания vs Фактические значения ({best_model_name}) - Первые {sample_size} точек')
    plt.xlabel('Временные точки')
    plt.ylabel('Цена (USD)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'best_model_{best_model_name}_predictions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # График ошибок
    plt.figure(figsize=(12, 5))
    errors = predictions_original - y_test_seq_original
    plt.hist(errors, bins=50, alpha=0.7, edgecolor='black')
    plt.axvline(x=errors.mean(), color='r', linestyle='--', 
                label=f'Средняя ошибка: {errors.mean():.2f}')
    plt.axvline(x=errors.mean() + errors.std(), color='g', linestyle='--', alpha=0.5)
    plt.axvline(x=errors.mean() - errors.std(), color='g', linestyle='--', alpha=0.5)
    plt.title(f'Распределение ошибок предсказаний ({best_model_name})')
    plt.xlabel('Ошибка (Предсказание - Факт)')
    plt.ylabel('Частота')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'best_model_{best_model_name}_errors.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Сохранение результатов
    results_df = pd.DataFrame({
        'Actual': y_test_seq_original,
        'Predicted': predictions_original,
        'Error': errors,
        'Absolute_Error': np.abs(errors),
        'Percentage_Error': np.abs(errors) / y_test_seq_original * 100
    })
    
    results_df.to_csv(f'best_model_{best_model_name}_results.csv', index=False)
    
    print(f"\nРезультаты сохранены в 'best_model_{best_model_name}_results.csv'")
    print(f"Средняя абсолютная ошибка: {results_df['Absolute_Error'].mean():.2f}")
    print(f"Медианная абсолютная ошибка: {results_df['Absolute_Error'].median():.2f}")
    print(f"Максимальная абсолютная ошибка: {results_df['Absolute_Error'].max():.2f}")
    
    return predictions_original, y_test_seq_original, results_df

def main():
    """Основная функция для запуска всего пайплайна"""
    
    print(f"{'='*60}")
    print("ПРОГНОЗИРОВАНИЕ ЦЕН КРИПТОВАЛЮТ С ИСПОЛЬЗОВАНИЕМ МАШИННОГО ОБУЧЕНИЯ")
    print(f"{'='*60}")
    
    try:
        # 1. Загрузка данных
        print("\n1. ЗАГРУЗКА ДАННЫХ...")
        df = load_crypto_data()
        
        # 2. Анализ и подготовка данных
        print("\n2. АНАЛИЗ И ПОДГОТОВКА ДАННЫХ...")
        btc_df = analyze_and_prepare_data(df, 'Bitcoin')
        
        # 3. Подготовка признаков для моделирования
        print("\n3. ПОДГОТОВКА ПРИЗНАКОВ...")
        (X_train, y_train, X_val, y_val, 
         X_test, y_test, scaler_y, feature_columns) = prepare_features_for_modeling(btc_df)
        
        # 4. Обучение ML моделей
        print("\n4. ОБУЧЕНИЕ МОДЕЛЕЙ МАШИННОГО ОБУЧЕНИЯ...")
        ml_models, ml_results = train_ml_models(X_train, y_train, X_val, y_val)
        
        # 5. Подготовка данных для LSTM
        print("\n5. ПОДГОТОВКА ДАННЫХ ДЛЯ ГЛУБОКИХ МОДЕЛЕЙ...")
        seq_length = 30
        X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
        X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)
        X_test_seq, y_test_seq = create_sequences(X_test, y_test, seq_length)
        
        print(f"\nLSTM последовательности:")
        print(f"  Обучающие: {X_train_seq.shape}, {y_train_seq.shape}")
        print(f"  Валидационные: {X_val_seq.shape}, {y_val_seq.shape}")
        print(f"  Тестовые: {X_test_seq.shape}, {y_test_seq.shape}")
        
        # 6. Обучение глубоких моделей
        print("\n6. ОБУЧЕНИЕ ГЛУБОКИХ МОДЕЛЕЙ...")
        input_shape = (seq_length, X_train_seq.shape[2])
        
        (lstm_model, lstm_history, lstm_results_tuple,
         cnn_lstm_model, cnn_lstm_history, cnn_lstm_results_tuple) = train_deep_learning_models(
            X_train_seq, y_train_seq, X_val_seq, y_val_seq, input_shape, epochs=100
        )
        
        # 7. Сравнение всех моделей
        print("\n7. СРАВНЕНИЕ ВСЕХ МОДЕЛЕЙ...")
        best_model_name, comparison_df = compare_all_models(
            ml_results, lstm_results_tuple, cnn_lstm_results_tuple
        )
        
        # 8. Тестирование лучшей модели
        print("\n8. ТЕСТИРОВАНИЕ ЛУЧШЕЙ МОДЕЛИ...")
        predictions, actual, results_df = test_best_model(
            best_model_name, ml_models, ml_results,
            lstm_model, cnn_lstm_model,
            X_test_seq, y_test_seq, X_test, y_test,
            scaler_y, seq_length
        )
        
        # 9. Сохранение сравнения моделей
        comparison_df.to_csv('models_comparison.csv', index=False)
        print(f"\nСравнение моделей сохранено в 'models_comparison.csv'")
        
        # 10. Финальный отчет
        print(f"\n{'='*60}")
        print("АНАЛИЗ ЗАВЕРШЕН УСПЕШНО!")
        print(f"{'='*60}")
        print(f"Лучшая модель: {best_model_name}")
        print(f"Тестовый R² Score: {r2_score(actual, predictions):.4f}")
        print(f"Все результаты сохранены в соответствующих файлах.")
        print(f"{'='*60}")
        
        return {
            'df': df,
            'btc_df': btc_df,
            'ml_models': ml_models,
            'ml_results': ml_results,
            'lstm_model': lstm_model,
            'cnn_lstm_model': cnn_lstm_model,
            'best_model': best_model_name,
            'comparison_df': comparison_df,
            'predictions': predictions,
            'actual': actual,
            'results_df': results_df
        }
        
    except Exception as e:
        print(f"\n{'='*60}")
        print(f"ОШИБКА В ВЫПОЛНЕНИИ ПРОГРАММЫ:")
        print(f"{str(e)}")
        print(f"{'='*60}")
        import traceback
        traceback.print_exc()
        return None

# Запуск основной функции
if __name__ == "__main__":
    results = main()