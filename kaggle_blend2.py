import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# --- [STEP 1] 데이터 로드 및 전처리 (기존과 동일) ---
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

## [추가] 1. 파생 변수 생성
for df in [train, test]:
    df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
    df['Total_sqr_footage'] = (df['GrLivArea'] + df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF'])
    df['TotalBath'] = (df['FullBath'] + (0.5 * df['HalfBath']) + df['BsmtFullBath'] + (0.5 * df['BsmtHalfBath']))
    df['HouseAge'] = df['YrSold'] - df['YearBuilt']
    df['Total_Garage_Area'] = (df['GarageArea'] + df['GarageCars'])
    ##[수정] 결측치 방어 코드 추가
    df.fillna(df.median(numeric_only=True), inplace=True)

# 타겟 로그 변환 
y_log = np.log1p(train['SalePrice'].values.reshape(-1, 1)).astype(float)

# [수정!!] 피처 리스트 업데이트 (파생 변수 포함) [수정!!] 새로 만든 파생 변수들 모두 리스트에 포함.
numeric_features = ['OverallQual', 'GrLivArea', 'GarageCars', 'TotalSF', 
                    'Total_sqr_footage', 'TotalBath', 'HouseAge', 'Total_Garage_Area']
categorical_features = ['MSZoning', 'Neighborhood', 'HouseStyle']

# 인코딩 및 스케일링
all_data = pd.concat((train[numeric_features + categorical_features],
                      test[numeric_features + categorical_features]))
all_data = pd.get_dummies(all_data)

X_train_raw = all_data[:len(train)].values.astype(float)
X_test_raw = all_data[len(train):].values.astype(float)

X_min = X_train_raw.min(axis=0)
X_max = X_train_raw.max(axis=0)
X_train_scaled = (X_train_raw - X_min) / (X_max - X_min + 1e-9)
X_test_scaled = (X_test_raw - X_min) / (X_max - X_min + 1e-9)

n_features = X_train_scaled.shape[1]

# --- [STEP 2] 뉴럴 네트워크 모델 정의 및 학습 (Drop out 추가) ---
# 기존의 W, b 초기화 및 for 루프 코드는 이제 필요 없으므로 삭제하거나 주석 처리.
##[수정] 뉴럴네트워크 (더 깊고 안정적으로 dense 층 증가)

model = models.Sequential([
    layers.Dense(256, activation='relu', input_shape=(n_features,)),
    layers.Dropout(0.3),  ##[추가] 과적합 방지 (Dropout)
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(64, activation='relu'),
    layers.Dense(1)
])

model.compile(optimizer='adam', loss='mse')

##[추가수정] 가장 성적이 좋은 순간의 가중치를 복구하는 조기 종료 기능
early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)


# 실제 학습 시작 (epochs를 늘리고 실시간 확인을 위해 validation 유지)
history = model.fit(X_train_scaled, y_log, 
                    epochs=1000, 
                    batch_size=32, 
                    validation_split=0.2, 
                    verbose=1)

# [!!수정]--- [STEP 3] 예측 및 앙상블(Blending) --- 앙상블 전략 수정
pred_nn = np.expm1(model.predict(X_test_scaled)).flatten()

# [수정] 수동 모델 결과 불러오기 ('my_submission_v3.csv')
manual_result = pd.read_csv('my_submission_v3.csv')
pred_manual = manual_result['SalePrice'].values


# [제거] 1. 뉴럴 네트워크 예측
#pred_nn_log = model.predict(X_test_scaled)

# [수정] 2. 앙상블(Blending)_이전에 성공했던 수동 모델 결과 활용
# [수정] 성능이 더 좋은 수동 모델에 가중치를 더 준다. (수동 : nn, 7 : 3 or 6 : 4)
# 파일이 같은 폴더에 있어야 함.
# 제거final_prediction_manual = manual_result['SalePrice'].values

#[수정]앙상블 수행

# 만약 이전 수동 모델 예측값이 final_prediction_manual 변수에 있다면 아래처럼 섞기.
# final_predictions = (pred_nn * 0.8) + (final_prediction_manual * 0.2)
# 없다면 생략하고 pred_nn만 사용해도 무방.
final_predictions = (pred_nn * 0.45) + (pred_manual * 0.55)

submission = pd.DataFrame({
    'Id': test['Id'],
    'SalePrice': final_predictions
})
submission.to_csv('my_submission_blend4.csv', index=False)
print("앙상블 모델 예측 완료!")