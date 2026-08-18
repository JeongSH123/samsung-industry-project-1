import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from xgboost import XGBRegressor


# =====================================================
# 1. 데이터 불러오기
# =====================================================

df = pd.read_csv("CO2 Emissions_Canada.csv").drop_duplicates().copy()

TARGET = "Fuel Consumption Comb (L/100 km)"

FEATURES = [
    "Engine Size(L)",
    "Fuel Type",
    "Vehicle Class",
    "Transmission"
]

X = df[FEATURES]
y = df[TARGET]


# =====================================================
# 2. Train / Test 분리
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# =====================================================
# 3. 전처리 함수
# =====================================================

def make_preprocessor():

    return ColumnTransformer([

        (
            "num",
            "passthrough",
            ["Engine Size(L)"]
        ),

        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            [
                "Fuel Type",
                "Vehicle Class",
                "Transmission"
            ]
        )

    ])


# =====================================================
# 4. 모델 및 탐색 범위
# =====================================================

models = {

    # -------------------------------------------------
    # Extra Trees
    # -------------------------------------------------
    "Extra Trees": (

        ExtraTreesRegressor(
            random_state=42,
            n_jobs=-1
        ),

        {
            "model__n_estimators":
                [300, 500, 700],

            "model__max_depth":
                [None, 18, 28],

            "model__min_samples_split":
                [2, 4, 6],

            "model__min_samples_leaf":
                [1, 2, 3],

            "model__max_features":
                [1.0, 0.8, "sqrt"]
        }
    ),


    # -------------------------------------------------
    # Random Forest
    # -------------------------------------------------
    "Random Forest": (

        RandomForestRegressor(
            random_state=42,
            n_jobs=-1
        ),

        {
            "model__n_estimators":
                [300, 500, 700],

            "model__max_depth":
                [None, 18, 28],

            "model__min_samples_split":
                [2, 4, 6],

            "model__min_samples_leaf":
                [1, 2, 3],

            "model__max_features":
                [1.0, 0.8, "sqrt"]
        }
    ),


    # -------------------------------------------------
    # XGBoost
    # -------------------------------------------------
    "XGBoost": (

        XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            tree_method="hist"
        ),

        {
            "model__n_estimators":
                [300, 500, 700],

            "model__max_depth":
                [3, 4, 5, 6],

            "model__learning_rate":
                [0.02, 0.04, 0.06, 0.08],

            "model__subsample":
                [0.8, 0.9, 1.0],

            "model__colsample_bytree":
                [0.8, 0.9, 1.0],

            "model__reg_lambda":
                [1, 2, 4]
        }
    )
}


# =====================================================
# 5. RandomizedSearchCV
# =====================================================

results = []

best_models = {}


for name, (regressor, params) in models.items():

    print()
    print("=" * 60)
    print(f"{name} 튜닝 시작")
    print("=" * 60)


    pipeline = Pipeline([

        (
            "preprocess",
            make_preprocessor()
        ),

        (
            "model",
            regressor
        )

    ])


    search = RandomizedSearchCV(

        estimator=pipeline,

        param_distributions=params,

        n_iter=8,

        cv=3,

        scoring="r2",

        random_state=42,

        n_jobs=-1,

        refit=True,

        verbose=1
    )


    search.fit(
        X_train,
        y_train
    )


    # -------------------------------------------------
    # Test 예측
    # -------------------------------------------------

    prediction = search.predict(
        X_test
    )


    # -------------------------------------------------
    # 성능 계산
    # -------------------------------------------------

    r2 = r2_score(
        y_test,
        prediction
    )

    mse = mean_squared_error(
        y_test,
        prediction
    )

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(
        y_test,
        prediction
    )


    results.append({

        "Model": name,

        "CV R²":
            search.best_score_,

        "Test R²":
            r2,

        "MSE":
            mse,

        "RMSE":
            rmse,

        "MAE":
            mae,

        "Best Params":
            search.best_params_
    })


    best_models[name] = (
        search.best_estimator_
    )


    print("\nBest Parameters")

    print(
        search.best_params_
    )


    print(
        f"\nTest R² : {r2:.4f}"
    )

    print(
        f"MSE     : {mse:.4f}"
    )

    print(
        f"RMSE    : {rmse:.4f}"
    )

    print(
        f"MAE     : {mae:.4f}"
    )


# =====================================================
# 6. 결과 비교
# =====================================================

results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    "Test R²",
    ascending=False
)


print()
print("=" * 70)
print("최종 모델 비교")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)


# =====================================================
# 7. 최고 모델 선정
# =====================================================

winner = results_df.iloc[0]["Model"]

final_model = best_models[winner]


print()
print("=" * 70)

print(
    f"최종 선정 모델 : {winner}"
)

print("=" * 70)


# =====================================================
# 8. 최종 모델 저장
# =====================================================

joblib.dump(

    final_model,

    "fuel_consumption_tuned_best_model.joblib"

)


# =====================================================
# 9. 결과 CSV 저장
# =====================================================

results_df.to_csv(

    "tuned_model_results.csv",

    index=False,

    encoding="utf-8-sig"
)


print()
print("저장 완료")
print("- tuned_model_results.csv")
print("- fuel_consumption_tuned_best_model.joblib")
