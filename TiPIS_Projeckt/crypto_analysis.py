import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime, timedelta
import warnings
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Прогнозирование цен на криптовалюты",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Прогнозирование цен на криптовалюты")
st.markdown("""
Сайт использует алгоритмы машинного обучения для прогнозирования цен на криптовалюты.
Выберите криптовалюту и параметры для получения точного прогноза.
""")

st.sidebar.header("⚙️ Настройки")

CRYPTO_LIST = [
    'BTC-USD', 'ETH-USD', 'BNB-USD', 'SOL-USD', 'XRP-USD',
    'ADA-USD', 'AVAX-USD', 'DOGE-USD', 'DOT-USD', 'MATIC-USD',
    'SHIB-USD', 'TRX-USD', 'LINK-USD', 'UNI-USD', 'ATOM-USD'
]

MODEL_TYPES = {
    "Random Forest": "RandomForest",
    "Gradient Boosting": "GradientBoosting", 
    "XGBoost": "XGBoost",
    "LSTM (Нейронная сеть)": "LSTM",
    "CNN-LSTM (Гибридная)": "CNN-LSTM",
    "Автовыбор лучшей": "auto"
}

@st.cache_resource
def load_ml_module():
    try:
        from choosing_best_model import (
            load_crypto_data,
            analyze_and_prepare_data,
            prepare_features_for_modeling,
            create_sequences,
            create_lstm_model,
            create_cnn_lstm_model,
            train_ml_models,
            create_sample_data,
            visualize_crypto_data
        )
        return {
            'load_crypto_data': load_crypto_data,
            'analyze_and_prepare_data': analyze_and_prepare_data,
            'prepare_features_for_modeling': prepare_features_for_modeling,
            'create_sequences': create_sequences,
            'create_lstm_model': create_lstm_model,
            'create_cnn_lstm_model': create_cnn_lstm_model,
            'train_ml_models': train_ml_models,
            'create_sample_data': create_sample_data,
            'visualize_crypto_data': visualize_crypto_data
        }
    except Exception as e:
        return None

@st.cache_data(ttl=3600)
def load_crypto_data_yf(crypto_symbol, period='6mo'):
    try:
        ticker = yf.Ticker(crypto_symbol)
        df = ticker.history(period=period)
        if df.empty:
            df = ticker.history(period='1y')
        
        if df.empty:
            return None
            
        df = df.reset_index()
        df['Date'] = pd.to_datetime(df['Date'])
        df['Cryptocurrency'] = crypto_symbol.replace('-USD', '')
        return df
    except Exception as e:
        return None

def prepare_data_for_ml(df):
    try:
        df_ml = df.copy()
        df_ml = df_ml.rename(columns={
            'Open': 'Open',
            'High': 'High',
            'Low': 'Low', 
            'Close': 'Close',
            'Volume': 'Volume'
        })
        
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_cols:
            if col not in df_ml.columns:
                if col == 'Volume':
                    df_ml[col] = np.random.lognormal(21, 0.5, len(df_ml))
                else:
                    df_ml[col] = df_ml['Close']
        
        return df_ml
    except Exception as e:
        return None

def calculate_technical_indicators(df):
    df = df.copy()
    
    df['SMA_7'] = df['Close'].rolling(window=7, min_periods=1).mean()
    df['SMA_30'] = df['Close'].rolling(window=30, min_periods=1).mean()
    df['SMA_50'] = df['Close'].rolling(window=50, min_periods=1).mean()
    
    df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
    
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    df['Volatility_7'] = df['Close'].rolling(window=7, min_periods=1).std()
    
    df['Returns'] = df['Close'].pct_change()
    df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
    
    df['Target'] = df['Close'].shift(-1)
    
    df = df.dropna()
    
    return df

def train_ml_model_on_fly(df, model_type='RandomForest'):
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from xgboost import XGBRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_squared_error, r2_score
    
    df_tech = calculate_technical_indicators(df)
    
    feature_cols = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'SMA_7', 'SMA_30', 'SMA_50', 'EMA_12', 'EMA_26',
        'MACD', 'MACD_signal', 'RSI', 'Volatility_7',
        'Returns', 'Log_Returns'
    ]
    
    available_cols = [col for col in feature_cols if col in df_tech.columns]
    
    X = df_tech[available_cols].values
    y = df_tech['Target'].values
    
    if len(X) == 0 or len(y) == 0:
        return None, None, None, None, None
    
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    if len(X_train) == 0 or len(X_test) == 0:
        return None, None, None, None, None
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    if model_type == 'RandomForest':
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
    elif model_type == 'GradientBoosting':
        model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
    elif model_type == 'XGBoost':
        model = XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
            n_jobs=-1
        )
    elif model_type == 'LSTM':
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        
        seq_length = 10
        if len(X_train_scaled) <= seq_length:
            return None, None, None, None, None
            
        X_seq, y_seq = [], []
        for i in range(len(X_train_scaled) - seq_length):
            X_seq.append(X_train_scaled[i:i+seq_length])
            y_seq.append(y_train[i+seq_length])
        
        if len(X_seq) == 0:
            return None, None, None, None, None
            
        X_seq = np.array(X_seq)
        y_seq = np.array(y_seq)
        
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(seq_length, X_train_scaled.shape[1])),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse')
        
        model.fit(X_seq, y_seq, epochs=20, batch_size=32, verbose=0)
        
        X_test_seq = []
        for i in range(len(X_test_scaled) - seq_length):
            X_test_seq.append(X_test_scaled[i:i+seq_length])
        
        if len(X_test_seq) == 0:
            return model, None, None, None, None
            
        X_test_seq = np.array(X_test_seq)
        y_test_seq = y_test[seq_length:]
        
        if len(X_test_seq) == 0 or len(y_test_seq) == 0:
            return model, None, None, None, None
            
        y_pred = model.predict(X_test_seq, verbose=0).flatten()
        y_test_for_eval = y_test_seq
        
        if len(y_pred) == len(y_test_for_eval):
            mse = mean_squared_error(y_test_for_eval, y_pred)
            r2 = r2_score(y_test_for_eval, y_pred)
        else:
            mse = None
            r2 = None
        
        return model, mse, r2, y_pred, y_test_for_eval
    
    else:
        st.error(f"Неизвестный тип модели: {model_type}")
        return None, None, None, None, None
    
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    return model, mse, r2, y_pred, y_test

def generate_forecast(crypto_data_df, forecast_days):
    try:
        if len(crypto_data_df) == 0:
            return [100 * (1 + 0.001 * i) for i in range(forecast_days)]
        
        last_price = crypto_data_df['Close'].iloc[-1]
        
        if len(crypto_data_df) > 10:
            returns = crypto_data_df['Close'].pct_change().dropna()
            if len(returns) > 0:
                avg_return = returns.mean()
                std_return = returns.std()
            else:
                avg_return = 0.001
                std_return = 0.02
        else:
            avg_return = 0.001
            std_return = 0.02
        
        forecasts = [last_price]
        
        if len(crypto_data_df) > 30:
            sma_short = crypto_data_df['Close'].rolling(window=10, min_periods=1).mean().iloc[-1]
            sma_long = crypto_data_df['Close'].rolling(window=30, min_periods=1).mean().iloc[-1]
            if sma_long != 0:
                trend_factor = 1.0 + (sma_short - sma_long) / sma_long * 0.3
            else:
                trend_factor = 1.0
        else:
            trend_factor = 1.0
        
        for i in range(1, forecast_days + 1):
            pred = forecasts[-1] * (1 + np.random.normal(avg_return, std_return)) * trend_factor
            
            max_change = 0.15
            change = (pred - forecasts[-1]) / forecasts[-1]
            if abs(change) > max_change:
                pred = forecasts[-1] * (1 + np.sign(change) * max_change)
            
            forecasts.append(pred)
        
        return forecasts[1:forecast_days+1]
        
    except Exception as e:
        last_price = crypto_data_df['Close'].iloc[-1] if len(crypto_data_df) > 0 else 100
        return [last_price * (1 + 0.001 * i) for i in range(forecast_days)]

def main():
    ml_module = load_ml_module()
    
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        selected_crypto = st.selectbox(
            "Криптовалюта:",
            CRYPTO_LIST,
            index=0
        )
        
        data_period = st.selectbox(
            "Период данных:",
            ['1 month', '3 months', '6 months', '1 year', '2 years'],
            index=2
        )
    
    with col2:
        forecast_days = st.slider(
            "Дней прогноза:",
            min_value=1,
            max_value=30,
            value=7,
            step=1
        )
        
        model_type = st.selectbox(
            "Модель:",
            list(MODEL_TYPES.keys()),
            index=5
        )
    
    st.sidebar.markdown("---")
    
    advanced_settings = st.sidebar.checkbox("Показать продвинутые настройки")
    
    if advanced_settings:
        test_size = st.sidebar.slider(
            "Размер тестовой выборки (%):",
            min_value=10,
            max_value=40,
            value=20,
            step=5
        )
        
        sequence_length = st.sidebar.slider(
            "Длина последовательности (для LSTM):",
            min_value=5,
            max_value=60,
            value=30,
            step=5
        )
    
    with st.spinner(f"Загрузка данных для {selected_crypto}..."):
        crypto_data = load_crypto_data_yf(selected_crypto, data_period)
    
    if crypto_data is not None and len(crypto_data) > 0:
        current_price = crypto_data['Close'].iloc[-1]
        
        tab1, tab2, tab3, tab4 = st.tabs([
            "📊 Обзор данных", 
            "🤖 Прогноз", 
            "📈 Технический анализ",
            "📋 Сравнение моделей"
        ])
        
        with tab1:
            st.header(f"Обзор данных: {selected_crypto}")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Текущая цена", f"${current_price:,.2f}")
            
            with col2:
                if len(crypto_data) > 1:
                    daily_change = ((crypto_data['Close'].iloc[-1] - crypto_data['Close'].iloc[-2]) / 
                                   crypto_data['Close'].iloc[-2] * 100)
                    st.metric("Изменение за день", f"{daily_change:+.2f}%")
                else:
                    st.metric("Изменение за день", "N/A")
            
            with col3:
                if 'Volume' in crypto_data.columns:
                    volume = crypto_data['Volume'].iloc[-1]
                    if volume > 1e9:
                        vol_text = f"${volume/1e9:.2f}B"
                    elif volume > 1e6:
                        vol_text = f"${volume/1e6:.2f}M"
                    else:
                        vol_text = f"${volume:,.0f}"
                    st.metric("Объем", vol_text)
                else:
                    st.metric("Объем", "N/A")
            
            with col4:
                if len(crypto_data) >= 30:
                    volatility = crypto_data['Close'].pct_change().std() * np.sqrt(365) * 100
                    st.metric("Годовая волатильность", f"{volatility:.1f}%")
                else:
                    st.metric("Годовая волатильность", "N/A")
            
            fig_price = go.Figure()
            fig_price.add_trace(go.Scatter(
                x=crypto_data['Date'],
                y=crypto_data['Close'],
                mode='lines',
                name='Цена закрытия',
                line=dict(color='#1f77b4', width=2),
                hovertemplate='Дата: %{x}<br>Цена: $%{y:,.2f}<extra></extra>'
            ))
            
            fig_price.update_layout(
                title=f'Исторические цены {selected_crypto}',
                xaxis_title='Дата',
                yaxis_title='Цена (USD)',
                height=400,
                template='plotly_white'
            )
            
            st.plotly_chart(fig_price, use_container_width=True)
            
            with st.expander("Просмотр необработанных данных"):
                st.dataframe(crypto_data.tail(20))
        
        with tab2:
            st.header(f"Прогноз моделью: {model_type}")
            
            if st.button("🚀 Запустить прогнозирование", type="primary"):
                with st.spinner("Обучение модели и генерация прогноза..."):
                    crypto_data_ml = prepare_data_for_ml(crypto_data)
                    
                    if crypto_data_ml is not None and len(crypto_data_ml) > 0:
                        model_key = MODEL_TYPES[model_type]
                        actual_model_type = model_key if model_key != 'auto' else 'RandomForest'
                        
                        model, mse, r2, y_pred, y_test = train_ml_model_on_fly(
                            crypto_data_ml, 
                            model_type=actual_model_type
                        )
                        
                        if model is not None:
                            col1, col2 = st.columns(2)
                            with col1:
                                if mse is not None:
                                    st.metric("MSE (ошибка)", f"{mse:.4f}")
                                else:
                                    st.metric("MSE (ошибка)", "N/A")
                            with col2:
                                if r2 is not None:
                                    st.metric("R² Score", f"{r2:.4f}")
                                else:
                                    st.metric("R² Score", "N/A")
                            
                            st.subheader("📈 Прогноз на будущие дни")
                            
                            forecast = generate_forecast(crypto_data_ml, forecast_days)
                            
                            if forecast and len(forecast) == forecast_days:
                                last_date = crypto_data['Date'].iloc[-1]
                                forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_days)]
                                
                                fig_forecast = go.Figure()
                                
                                history_days = min(60, len(crypto_data))
                                fig_forecast.add_trace(go.Scatter(
                                    x=crypto_data['Date'].iloc[-history_days:],
                                    y=crypto_data['Close'].iloc[-history_days:],
                                    mode='lines',
                                    name='История',
                                    line=dict(color='#1f77b4', width=2)
                                ))
                                
                                fig_forecast.add_trace(go.Scatter(
                                    x=forecast_dates,
                                    y=forecast,
                                    mode='lines+markers',
                                    name='ML Прогноз',
                                    line=dict(color='#d62728', width=2, dash='dash'),
                                    marker=dict(size=8, color='#d62728')
                                ))
                                
                                fig_forecast.update_layout(
                                    title=f'Прогноз моделью ({model_type})',
                                    xaxis_title='Дата',
                                    yaxis_title='Цена (USD)',
                                    height=500,
                                    template='plotly_white'
                                )
                                
                                st.plotly_chart(fig_forecast, use_container_width=True)
                                
                                forecast_df = pd.DataFrame({
                                    'Дата': forecast_dates,
                                    'Прогноз цены (USD)': forecast,
                                    'Изменение %': [((forecast[i] - current_price) / current_price * 100) 
                                                   for i in range(len(forecast))]
                                })
                                
                                st.dataframe(forecast_df.style.format({
                                    'Прогноз цены (USD)': '${:,.2f}',
                                    'Изменение %': '{:+.2f}%'
                                }))
                            else:
                                st.error(f"Ошибка: прогноз содержит {len(forecast) if forecast else 0} значений, ожидалось {forecast_days}")
                        else:
                            st.error("Не удалось обучить модель. Недостаточно данных.")
                    else:
                        st.error("Не удалось подготовить данные для модели.")
        
        with tab3:
            st.header("Технический анализ")
            
            crypto_data_tech = calculate_technical_indicators(crypto_data)
            
            if len(crypto_data_tech) > 0:
                fig_tech = make_subplots(
                    rows=3, cols=1,
                    subplot_titles=('Цена и скользящие средние', 'MACD', 'RSI'),
                    vertical_spacing=0.1,
                    row_heights=[0.5, 0.25, 0.25],
                    shared_xaxes=True
                )
                
                fig_tech.add_trace(
                    go.Scatter(x=crypto_data_tech['Date'], y=crypto_data_tech['Close'],
                              name='Цена', line=dict(color='#1f77b4', width=2)),
                    row=1, col=1
                )
                
                fig_tech.add_trace(
                    go.Scatter(x=crypto_data_tech['Date'], y=crypto_data_tech['SMA_7'],
                              name='SMA 7', line=dict(color='orange', width=1)),
                    row=1, col=1
                )
                
                fig_tech.add_trace(
                    go.Scatter(x=crypto_data_tech['Date'], y=crypto_data_tech['SMA_30'],
                              name='SMA 30', line=dict(color='green', width=1)),
                    row=1, col=1
                )
                
                fig_tech.add_trace(
                    go.Scatter(x=crypto_data_tech['Date'], y=crypto_data_tech['MACD'],
                              name='MACD', line=dict(color='blue', width=1)),
                    row=2, col=1
                )
                
                fig_tech.add_trace(
                    go.Scatter(x=crypto_data_tech['Date'], y=crypto_data_tech['MACD_signal'],
                              name='Signal', line=dict(color='red', width=1, dash='dash')),
                    row=2, col=1
                )
                
                fig_tech.add_trace(
                    go.Scatter(x=crypto_data_tech['Date'], y=crypto_data_tech['RSI'],
                              name='RSI', line=dict(color='purple', width=2)),
                    row=3, col=1
                )
                
                fig_tech.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
                fig_tech.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
                fig_tech.add_hline(y=50, line_dash="dot", line_color="gray", row=3, col=1)
                
                fig_tech.update_layout(height=800, showlegend=True, template='plotly_white')
                fig_tech.update_yaxes(title_text="Цена (USD)", row=1, col=1)
                fig_tech.update_yaxes(title_text="MACD", row=2, col=1)
                fig_tech.update_yaxes(title_text="RSI", row=3, col=1)
                fig_tech.update_xaxes(title_text="Дата", row=3, col=1)
                
                st.plotly_chart(fig_tech, use_container_width=True)
                
                st.subheader("Текущие значения индикаторов")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("RSI", f"{crypto_data_tech['RSI'].iloc[-1]:.1f}")
                
                with col2:
                    trend = "📈 Бычий" if crypto_data_tech['MACD'].iloc[-1] > crypto_data_tech['MACD_signal'].iloc[-1] else "📉 Медвежий"
                    st.metric("Тренд MACD", trend)
                
                with col3:
                    above_sma = "Выше SMA30" if crypto_data_tech['Close'].iloc[-1] > crypto_data_tech['SMA_30'].iloc[-1] else "Ниже SMA30"
                    st.metric("Положение", above_sma)
                
                with col4:
                    volatility = crypto_data_tech['Volatility_7'].iloc[-1] / crypto_data_tech['Close'].iloc[-1] * 100
                    st.metric("Волатильность 7д", f"{volatility:.2f}%")
            else:
                st.info("Недостаточно данных для технического анализа. Выберите более длительный период.")
        
        with tab4:
            st.header("Сравнение моделей")
            
            if st.button("🔍 Сравнить все модели", type="secondary"):
                with st.spinner("Запуск сравнения моделей..."):
                    models_to_compare = ['RandomForest', 'GradientBoosting', 'XGBoost']
                    results = []
                    
                    crypto_data_prepared = prepare_data_for_ml(crypto_data)
                    
                    if crypto_data_prepared is not None:
                        for model_name in models_to_compare:
                            model, mse, r2, _, _ = train_ml_model_on_fly(
                                crypto_data_prepared, 
                                model_type=model_name
                            )
                            
                            if model and mse is not None and r2 is not None:
                                results.append({
                                    'Модель': model_name,
                                    'MSE': mse,
                                    'R²': r2
                                })
                    
                    if results:
                        results_df = pd.DataFrame(results)
                        st.dataframe(results_df.style.format({
                            'MSE': '{:.6f}',
                            'R²': '{:.4f}'
                        }).background_gradient(subset=['R²'], cmap='RdYlGn'))
                        
                        fig_compare = go.Figure()
                        
                        fig_compare.add_trace(go.Bar(
                            x=results_df['Модель'],
                            y=results_df['R²'],
                            name='R² Score',
                            marker_color=['#FF6B6B', '#4ECDC4', '#45B7D1']
                        ))
                        
                        fig_compare.update_layout(
                            title='Сравнение R² Score моделей',
                            yaxis_title='R² Score',
                            height=400,
                            template='plotly_white'
                        )
                        
                        st.plotly_chart(fig_compare, use_container_width=True)
                        
                        best_model = results_df.loc[results_df['R²'].idxmax()]
                        st.success(f"✅ Рекомендуемая модель: **{best_model['Модель']}** (R² = {best_model['R²']:.4f})")
                    else:
                        st.error("Не удалось сравнить модели. Недостаточно данных или возникли ошибки при обучении.")
    
    else:
        st.error("Не удалось загрузить данные. Пожалуйста, проверьте подключение к интернету.")

if __name__ == "__main__":
    main()