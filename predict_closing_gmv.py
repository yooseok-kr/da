#!/usr/bin/env python3
"""
랜덤포레스트 회귀 모델을 사용한 일일 마감 GMV 예측
Random Forest Regression Model for Daily Closing GMV Prediction
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# 시드 설정 for reproducibility
np.random.seed(42)

def generate_sample_gmv_data(days=90):
    """
    샘플 GMV 데이터 생성 (실제 환경에서는 DB에서 가져옴)
    Generate sample GMV data (in production, this would come from database)
    """
    dates = pd.date_range(end=datetime.now().date(), periods=days, freq='D')

    # 기본 GMV 트렌드 생성
    base_gmv = 500_000_000  # 5억 기준

    data = []
    for i, date in enumerate(dates):
        # 요일 효과 (주말 증가)
        dow = date.dayofweek
        dow_effect = 1.0
        if dow == 5:  # 토요일
            dow_effect = 1.25
        elif dow == 6:  # 일요일
            dow_effect = 1.15
        elif dow == 4:  # 금요일
            dow_effect = 1.10

        # 월말 효과
        day_of_month = date.day
        eom_effect = 1.0 + (0.1 * (day_of_month / 30))

        # 성장 트렌드
        growth_factor = 1.0 + (i * 0.002)

        # 랜덤 노이즈
        noise = np.random.uniform(0.9, 1.1)

        # 시간대별 누적 GMV (14시까지의 누적)
        hour_14_ratio = np.random.uniform(0.55, 0.65)

        final_gmv = base_gmv * dow_effect * eom_effect * growth_factor * noise
        gmv_at_14 = final_gmv * hour_14_ratio

        data.append({
            'date': date,
            'day_of_week': dow,
            'day_of_month': day_of_month,
            'month': date.month,
            'is_weekend': 1 if dow >= 5 else 0,
            'gmv_at_14': gmv_at_14,
            'final_gmv': final_gmv
        })

    return pd.DataFrame(data)

def create_features(df):
    """피처 엔지니어링"""
    features = [
        'day_of_week',
        'day_of_month',
        'month',
        'is_weekend',
        'gmv_at_14',
    ]

    # 이전 일자 GMV (lag features)
    df['prev_day_gmv'] = df['final_gmv'].shift(1)
    df['prev_week_gmv'] = df['final_gmv'].shift(7)
    df['rolling_7d_avg'] = df['final_gmv'].rolling(window=7).mean()

    features.extend(['prev_day_gmv', 'prev_week_gmv', 'rolling_7d_avg'])

    return df, features

def train_random_forest_model(df, features):
    """랜덤포레스트 모델 학습"""
    # NaN 제거
    df_clean = df.dropna()

    X = df_clean[features]
    y = df_clean['final_gmv']

    # Train/Test 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 랜덤포레스트 모델
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # 모델 평가
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return model, mae, mape, r2

def predict_today_closing(model, df, features):
    """오늘 마감 GMV 예측"""
    today = datetime.now()

    # 오늘 데이터 준비 (14시 기준 데이터 시뮬레이션)
    latest_data = df.iloc[-1]

    # 오늘 피처 생성
    today_features = {
        'day_of_week': today.weekday(),
        'day_of_month': today.day,
        'month': today.month,
        'is_weekend': 1 if today.weekday() >= 5 else 0,
        'gmv_at_14': latest_data['gmv_at_14'] * np.random.uniform(0.98, 1.02),  # 시뮬레이션
        'prev_day_gmv': latest_data['final_gmv'],
        'prev_week_gmv': df.iloc[-7]['final_gmv'] if len(df) >= 7 else latest_data['final_gmv'],
        'rolling_7d_avg': df['final_gmv'].tail(7).mean()
    }

    X_today = pd.DataFrame([today_features])[features]
    prediction = model.predict(X_today)[0]

    return prediction, today_features

def format_currency(value):
    """금액 포맷팅"""
    if value >= 100_000_000:
        return f"{value/100_000_000:.2f}억원"
    elif value >= 10_000:
        return f"{value/10_000:.0f}만원"
    else:
        return f"{value:,.0f}원"

def main():
    print("=" * 60)
    print("🎯 랜덤포레스트 회귀 모델 - 오늘 마감 GMV 예측")
    print("=" * 60)
    print(f"📅 예측 일자: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print()

    # 1. 데이터 생성/로드
    print("📊 데이터 준비 중...")
    df = generate_sample_gmv_data(days=90)
    df, features = create_features(df)
    print(f"   - 학습 데이터: {len(df)} 일")
    print()

    # 2. 모델 학습
    print("🔧 랜덤포레스트 모델 학습 중...")
    model, mae, mape, r2 = train_random_forest_model(df, features)
    print(f"   - MAE: {format_currency(mae)}")
    print(f"   - MAPE: {mape*100:.2f}%")
    print(f"   - R² Score: {r2:.4f}")
    print()

    # 3. 피처 중요도
    print("📈 피처 중요도:")
    importance = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    for _, row in importance.iterrows():
        print(f"   - {row['feature']}: {row['importance']*100:.1f}%")
    print()

    # 4. 오늘 예측
    print("🎯 오늘 마감 GMV 예측:")
    prediction, today_features = predict_today_closing(model, df, features)

    print(f"   - 14시 기준 GMV: {format_currency(today_features['gmv_at_14'])}")
    print(f"   - 전일 GMV: {format_currency(today_features['prev_day_gmv'])}")
    print(f"   - 7일 평균: {format_currency(today_features['rolling_7d_avg'])}")
    print()
    print(f"   ✅ 예측 마감 GMV: {format_currency(prediction)}")

    # 신뢰 구간 (앙상블 예측의 표준편차 기반)
    tree_predictions = np.array([tree.predict(pd.DataFrame([today_features])[features])
                                  for tree in model.estimators_]).flatten()
    std = np.std(tree_predictions)
    lower_bound = prediction - 1.96 * std
    upper_bound = prediction + 1.96 * std

    print(f"   📊 95% 신뢰구간: {format_currency(lower_bound)} ~ {format_currency(upper_bound)}")
    print()
    print("=" * 60)

    return prediction

if __name__ == "__main__":
    main()
