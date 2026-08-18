from pathlib import Path
import io
import base64
import re

from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

# =========================================================
# 데이터 파일
# =========================================================
# 메인 분석/최종 모델은 PPT와 동일하게 12개 컬럼 원본 데이터를 사용합니다.
DATA_CANDIDATES = [
    BASE_DIR / "CO2 Emissions_Canada.csv",
    BASE_DIR / "CO2 Emissions_Canada(1).csv",
    BASE_DIR / "CO2 Emissions_Canada(3).csv",
    BASE_DIR / "CO2 Emissions_Canada(4).csv",
    BASE_DIR / "CO2 Emissions_Canada(5).csv",
]
DATA_PATH = next(
    (path for path in DATA_CANDIDATES if path.exists()),
    DATA_CANDIDATES[0],
)

# Model Year는 EDA와 추가 검증 설명에만 사용합니다.
# 최종 예측 입력 Feature에는 포함하지 않습니다.
YEAR_DATA_CANDIDATES = [
    BASE_DIR / "CO2_Emissions_Canada_with_Model_Year.csv",
    BASE_DIR / "CO2_Emissions_Canada_with_Model_Year(1).csv",
]
YEAR_DATA_PATH = next(
    (path for path in YEAR_DATA_CANDIDATES if path.exists()),
    YEAR_DATA_CANDIDATES[0],
)

MODEL_PATH = BASE_DIR / "fuel_consumption_xgboost_4feature_final.joblib"

TARGET = "Fuel Consumption Comb (L/100 km)"

# PPT 최종 결론: Model Year 제외, 4개 Feature 유지
FINAL_FEATURES = [
    "Engine Size(L)",
    "Fuel Type",
    "Vehicle Class",
    "Transmission",
]

# PPT Residual 상위 5% 기준
HIGH_RESIDUAL_THRESHOLD = 1.08

LEAKAGE_FEATURES = [
    "Fuel Consumption City (L/100 km)",
    "Fuel Consumption Hwy (L/100 km)",
    "Fuel Consumption Comb (mpg)",
    "CO2 Emissions(g/km)",
]

# =========================================================
# Data Description 기반 표시용 명칭
# =========================================================
# 중요:
# CSV와 ML 모델에는 원본 코드(X, Z, AS8 등)를 그대로 사용합니다.
# 아래 Mapping은 웹 화면과 그래프 라벨에만 사용합니다.

FUEL_TYPE_LABELS = {
    "X": "일반 휘발유",
    "Z": "고급 휘발유",
    "D": "디젤",
    "E": "에탄올 (E85)",
    "N": "천연가스",
}

TRANSMISSION_LABELS = {
    "A": "자동변속기",
    "AM": "자동화 수동변속기",
    "AS": "수동 선택 기능 자동변속기",
    "AV": "무단변속기(CVT)",
    "M": "수동변속기",
}

VEHICLE_CLASS_LABELS = {
    "COMPACT": "소형차",
    "FULL-SIZE": "대형 승용차",
    "MID-SIZE": "중형 승용차",
    "MINICOMPACT": "경소형차",
    "MINIVAN": "미니밴",
    "PICKUP TRUCK - SMALL": "소형 픽업트럭",
    "PICKUP TRUCK - STANDARD": "표준 픽업트럭",
    "SPECIAL PURPOSE VEHICLE": "특수목적차량",
    "STATION WAGON - MID-SIZE": "중형 스테이션왜건",
    "STATION WAGON - SMALL": "소형 스테이션왜건",
    "SUBCOMPACT": "준소형차",
    "SUV - SMALL": "소형 SUV",
    "SUV - STANDARD": "표준 SUV",
    "TWO-SEATER": "2인승 차량",
    "VAN - CARGO": "화물 밴",
    "VAN - PASSENGER": "승합 밴",
}

MODEL_LABELS = {
    "4WD": "Four-wheel Drive",
    "4X4": "Four-wheel Drive",
    "AWD": "All-wheel Drive",
    "FFV": "Flexible-fuel Vehicle",
    "SWB": "Short Wheelbase",
    "LWB": "Long Wheelbase",
    "EWB": "Extended Wheelbase",
}


def fuel_type_display_name(code):
    """Fuel Type 원본 코드를 Data Description 명칭으로 변환."""
    if pd.isna(code):
        return ""
    code = str(code)
    return FUEL_TYPE_LABELS.get(code, code)



def vehicle_class_display_name(code):
    """Vehicle Class 원본 값을 한글 표시명으로 변환."""
    if pd.isna(code):
        return ""
    code = str(code).strip()
    return VEHICLE_CLASS_LABELS.get(code, code)

def transmission_display_name(code):
    """
    예:
    A6   -> Automatic (6-speed)
    AS8  -> Automatic with Select Shift (8-speed)
    AV   -> Continuously Variable
    M6   -> Manual (6-speed)
    """
    if pd.isna(code):
        return ""

    code = str(code).strip()

    # 긴 prefix를 먼저 검사해야 A가 AM/AS/AV를 먼저 잡지 않습니다.
    for prefix in ("AM", "AS", "AV", "A", "M"):
        if code.startswith(prefix):
            label = TRANSMISSION_LABELS[prefix]
            gear = code[len(prefix):]

            if gear.isdigit():
                return f"{label} ({gear}-speed)"
            return label

    return code


def model_display_name(model):
    """
    Model 문자열 내부의 Data Description 약어만 웹 표시용으로 확장.
    예: 'MDX 4WD' -> 'MDX Four-wheel Drive'
    """
    if pd.isna(model):
        return ""

    display = str(model)

    # 단어 경계 기준으로 치환하여 모델명 일부를 잘못 바꾸는 것을 방지.
    for code, label in MODEL_LABELS.items():
        display = re.sub(rf"\b{re.escape(code)}\b", label, display)

    return display


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "CO2 Emissions_Canada.csv 파일을 app.py와 같은 폴더에 넣어주세요."
        )

    raw = pd.read_csv(DATA_PATH)

    # PPT 전처리 기준: 12개 컬럼이 모두 같은 완전 중복 1,103건 제거
    clean = raw.drop_duplicates().copy()
    return raw, clean


def load_year_data():
    """
    Model Year 데이터는 EDA/추가 검증 설명용입니다.
    최종 4-Feature XGBoost 학습·예측에는 사용하지 않습니다.
    """
    if not YEAR_DATA_PATH.exists():
        return None

    year_data = pd.read_csv(YEAR_DATA_PATH)

    if "Model Year" not in year_data.columns:
        return None

    return year_data


raw_df, df = load_data()
year_df = load_year_data()

print(
    f"[DATA CHECK] file={DATA_PATH.name} | "
    f"raw={len(raw_df):,} | "
    f"duplicates={raw_df.duplicated().sum():,} | "
    f"clean={len(df):,}"
)


def build_final_pipeline():
    """PPT 최종 4-Feature XGBoost Pipeline."""
    preprocessor = ColumnTransformer([
        (
            "num",
            "passthrough",
            ["Engine Size(L)"],
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            ["Fuel Type", "Vehicle Class", "Transmission"],
        ),
    ])

    return Pipeline([
        ("preprocess", preprocessor),
        (
            "model",
            XGBRegressor(
                objective="reg:squarederror",
                random_state=42,
                n_jobs=-1,
                tree_method="hist",

                # 4-Feature RandomizedSearchCV 최적 파라미터
                n_estimators=700,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=1.0,
                reg_lambda=4,
            ),
        ),
    ])


def load_or_train_model():
    """
    최종 예측 모델:
    - Model Year를 제외한 4개 Feature
    - 튜닝 완료 XGBoost
    - 저장된 모델이 없거나 Feature 구성이 다르면 전체 정제 데이터로 재학습
    """
    if MODEL_PATH.exists():
        try:
            loaded = joblib.load(MODEL_PATH)
            loaded_features = list(
                getattr(loaded, "feature_names_in_", [])
            )

            if loaded_features == FINAL_FEATURES:
                return loaded
        except Exception:
            pass

    X = df[FINAL_FEATURES]
    y = df[TARGET]

    model = build_final_pipeline()
    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)
    return model


final_model = load_or_train_model()


def fig_to_base64(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def small_fig():
    return plt.subplots(figsize=(6.2, 3.2))



@app.route("/favicon.ico")
def favicon():
    return ("", 204)


@app.route("/")
def home():
    return render_template("home.html", active="home")


@app.route("/data")
def data_structure():
    # 데이터 구조 페이지는 실제 모델 학습에 사용하는
    # 중복 제거 후 정제 데이터(df)를 기준으로 표시합니다.
    dtype_rows = [
        {"column": c, "dtype": str(df[c].dtype)}
        for c in df.columns
    ]

    # 웹 미리보기에서도 정제 데이터를 표시
    display_df = df.head(10).copy()

    if "Fuel Type" in display_df.columns:
        display_df["Fuel Type"] = display_df["Fuel Type"].apply(fuel_type_display_name)

    if "Transmission" in display_df.columns:
        display_df["Transmission"] = display_df["Transmission"].apply(
            transmission_display_name
        )

    if "Model" in display_df.columns:
        display_df["Model"] = display_df["Model"].apply(model_display_name)

    preview = display_df.to_html(
        classes="data-table",
        index=False,
        border=0,
    )

    return render_template(
        "data.html",
        active="data",
        rows=len(df),
        cols=len(df.columns),
        target=TARGET,
        dtype_rows=dtype_rows,
        preview=preview,
    )


@app.route("/preprocessing")
def preprocessing():
    original_rows = len(raw_df)
    missing_count = int(raw_df.isnull().sum().sum())
    duplicate_count = int(raw_df.duplicated().sum())
    clean_rows = len(df)

    missing_rows = [
        {"column": c, "count": int(raw_df[c].isnull().sum())}
        for c in raw_df.columns
    ]

    outlier_rows = []

    for col in ["Engine Size(L)", "Cylinders", TARGET]:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = int(
            ((df[col] < lower) | (df[col] > upper)).sum()
        )

        outlier_rows.append({
            "column": col,
            "lower": round(lower, 2),
            "upper": round(upper, 2),
            "count": count,
        })

    return render_template(
        "preprocessing.html",
        active="preprocessing",
        original_rows=original_rows,
        missing_count=missing_count,
        duplicate_count=duplicate_count,
        clean_rows=clean_rows,
        missing_rows=missing_rows,
        outlier_rows=outlier_rows,
        target=TARGET,
    )


@app.route("/eda")
def eda():
    charts = {}

    # 1. Target histogram
    fig, ax = small_fig()
    ax.hist(
        df[TARGET],
        bins=30,
        edgecolor="black",
        linewidth=1,
    )
    ax.set_xlabel("Combined Fuel Consumption (L/100 km)")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Fuel Consumption")
    fig.tight_layout()
    charts["target_hist"] = fig_to_base64(fig)

    # 1-1. Model Year별 평균 연료 소비량
    year_rows = []
    if year_df is not None:
        yearly = (
            year_df.groupby("Model Year")[TARGET]
            .agg(["mean", "count"])
            .reset_index()
        )

        fig, ax = plt.subplots(figsize=(6.5, 3.3))
        ax.plot(
            yearly["Model Year"],
            yearly["mean"],
            marker="o",
            linewidth=2,
        )
        ax.set_xlabel("Model Year")
        ax.set_ylabel("Average Fuel Consumption (L/100 km)")
        ax.set_title("Average Fuel Consumption by Model Year")
        ax.set_xticks(yearly["Model Year"])
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        charts["model_year"] = fig_to_base64(fig)

        year_rows = [
            {
                "year": int(row["Model Year"]),
                "mean": round(float(row["mean"]), 3),
                "count": int(row["count"]),
            }
            for _, row in yearly.iterrows()
        ]

    # 2. Engine Size
    engine_corr = df[["Engine Size(L)", TARGET]].corr().iloc[0, 1]

    fig, ax = small_fig()
    ax.scatter(
        df["Engine Size(L)"],
        df[TARGET],
        s=9,
        alpha=0.30,
    )
    ax.set_xlabel("Engine Size (L)")
    ax.set_ylabel("Combined Fuel Consumption (L/100 km)")
    ax.set_title("Engine Size vs Fuel Consumption")
    fig.tight_layout()
    charts["engine_scatter"] = fig_to_base64(fig)

    # 3. Cylinders
    cyl_corr = df[["Cylinders", TARGET]].corr().iloc[0, 1]

    cylinders = sorted(df["Cylinders"].unique())

    groups = [
        df.loc[df["Cylinders"] == c, TARGET].values
        for c in cylinders
    ]

    fig, ax = small_fig()
    ax.boxplot(
        groups,
        tick_labels=[str(int(c)) for c in cylinders],
        showfliers=False,
    )
    ax.set_xlabel("Cylinders")
    ax.set_ylabel("Combined Fuel Consumption (L/100 km)")
    ax.set_title("Fuel Consumption by Cylinders")
    fig.tight_layout()
    charts["cylinders"] = fig_to_base64(fig)

    # 4. Fuel Type - 내부 GroupBy는 원본 코드, 표시만 원래 명칭
    fuel_avg = (
        df.groupby("Fuel Type")[TARGET]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=False)
    )

    fuel_display_labels = [
        fuel_type_display_name(code)
        for code in fuel_avg.index
    ]

    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    ax.bar(
        fuel_display_labels,
        fuel_avg["mean"].values,
        edgecolor="black",
        linewidth=0.7,
    )
    ax.set_ylabel("Average Fuel Consumption")
    ax.set_title("Average Fuel Consumption by Fuel Type")
    ax.tick_params(axis="x", rotation=15, labelsize=8)
    fig.tight_layout()
    charts["fuel"] = fig_to_base64(fig)

    # 5. Vehicle Class
    vehicle_avg = (
        df.groupby("Vehicle Class")[TARGET]
        .mean()
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(6.4, 4.7))
    ax.barh(vehicle_avg.index, vehicle_avg.values)
    ax.set_xlabel("Average Fuel Consumption")
    ax.set_title("Vehicle Class")
    fig.tight_layout()
    charts["vehicle"] = fig_to_base64(fig)

    # 6. Transmission - 내부 GroupBy는 원본 코드, 표시만 원래 명칭
    trans_avg = (
        df.groupby("Transmission")[TARGET]
        .mean()
        .sort_values()
    )

    transmission_display_labels = [
        transmission_display_name(code)
        for code in trans_avg.index
    ]

    fig, ax = plt.subplots(figsize=(8.3, 7.2))
    ax.barh(
        transmission_display_labels,
        trans_avg.values,
    )
    ax.set_xlabel("Average Fuel Consumption")
    ax.set_title("Average Fuel Consumption by Transmission")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    charts["transmission"] = fig_to_base64(fig)

    # 7. Heatmap
    numeric = df.select_dtypes(include="number")
    corr = numeric.corr()

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    im = ax.imshow(corr.values, vmin=-1, vmax=1)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(
        corr.columns,
        rotation=90,
        fontsize=7,
    )

    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(
        corr.index,
        fontsize=7,
    )

    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            ax.text(
                j,
                i,
                f"{corr.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=6,
            )

    fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    charts["heatmap"] = fig_to_base64(fig)

    # HTML 표에는 원래 명칭 + 원본 코드 모두 제공
    fuel_rows = [
        {
            "label": fuel_type_display_name(idx),
            "code": str(idx),
            "count": int(row["count"]),
            "mean": round(float(row["mean"]), 3),
        }
        for idx, row in fuel_avg.iterrows()
    ]

    transmission_rows = [
        {
            "label": transmission_display_name(idx),
            "code": str(idx),
            "mean": round(float(value), 3),
        }
        for idx, value in trans_avg.items()
    ]

    return render_template(
        "eda.html",
        active="eda",
        charts=charts,
        mean=round(df[TARGET].mean(), 2),
        median=round(df[TARGET].median(), 2),
        minimum=round(df[TARGET].min(), 1),
        maximum=round(df[TARGET].max(), 1),
        engine_corr=round(float(engine_corr), 3),
        cyl_corr=round(float(cyl_corr), 3),
        fuel_rows=fuel_rows,
        transmission_rows=transmission_rows,
        year_rows=year_rows,
        has_model_year=(year_df is not None),
    )


@app.route("/features")
def feature_selection():
    importance = pd.DataFrame({
        "Feature": [
            "Engine Size(L)",
            "Fuel Type",
            "Vehicle Class",
            "Transmission",
            "Cylinders",
        ],
        "Importance": [
            1.2629,
            0.2509,
            0.1441,
            0.0851,
            0.0270,
        ],
    }).sort_values(
        "Importance",
        ascending=False,
    )

    fig, ax = small_fig()

    bars = ax.bar(
        importance["Feature"],
        importance["Importance"],
    )

    ax.set_ylabel("R² decrease")
    ax.set_title("Permutation Importance")
    ax.tick_params(
        axis="x",
        rotation=15,
    )

    for bar, value in zip(
        bars,
        importance["Importance"],
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.3f}",
            ha="center",
            fontsize=8,
        )

    fig.tight_layout()

    chart = fig_to_base64(fig)

    leakage_rows = [
        {
            "feature": f,
            "decision": "제외",
            "reason": r,
        }
        for f, r in zip(
            LEAKAGE_FEATURES,
            [
                "Combined Fuel Consumption 생성과 직접 연결",
                "Combined Fuel Consumption 생성과 직접 연결",
                "Target과 동일한 연비 정보를 다른 단위로 표현",
                "연료 소비와 직접적인 물리 관계",
            ],
        )
    ]

    importance_rows = [
        {
            "feature": r["Feature"],
            "importance": round(
                float(r["Importance"]),
                4,
            ),
        }
        for _, r in importance.iterrows()
    ]

    # PPT의 Model Year 추가 재튜닝 검증 결과
    model_year_validation = [
        {
            "model": "4-Feature",
            "test_r2": 0.9489,
            "mse": 0.4322,
            "rmse": 0.6574,
            "mae": 0.4685,
        },
        {
            "model": "5-Feature + Model Year",
            "test_r2": 0.9471,
            "mse": 0.4468,
            "rmse": 0.6685,
            "mae": 0.4753,
        },
    ]

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    labels = [r["model"] for r in model_year_validation]
    values = [r["test_r2"] for r in model_year_validation]
    bars = ax.bar(labels, values)
    ax.set_ylim(0.94, 0.952)
    ax.set_ylabel("Test R²")
    ax.set_title("Model Year 추가 재튜닝 검증")

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.00025,
            f"{value:.4f}",
            ha="center",
            fontsize=9,
        )

    fig.tight_layout()
    model_year_chart = fig_to_base64(fig)

    return render_template(
        "features.html",
        active="features",
        leakage_rows=leakage_rows,
        importance_rows=importance_rows,
        chart=chart,
        final_features=FINAL_FEATURES,
        model_year_validation=model_year_validation,
        model_year_chart=model_year_chart,
    )



@app.route("/tuning")
def tuning():
    """
    모델 성능 향상 과정 전용 페이지.
    초기 Random Forest와 튜닝 후 XGBoost를 비교하고,
    RandomizedSearchCV 탐색 구조와 최적 파라미터를 시각화합니다.
    """

    # 초기 기준 모델과 튜닝 후 최종 모델
    before_after = pd.DataFrame({
        "Stage": [
            "Initial Random Forest",
            "Tuned XGBoost",
        ],
        "R²": [
            0.9499,
            0.952640,
        ],
        "MSE": [
            0.4307,
            0.407153,
        ],
        "RMSE": [
            0.6563,
            0.638086,
        ],
        "MAE": [
            0.4672,
            0.460183,
        ],
    })

    tuned_models = pd.DataFrame({
        "Model": [
            "XGBoost",
            "Extra Trees",
            "Random Forest",
        ],
        "CV R²": [
            0.945575,
            0.943140,
            0.941207,
        ],
        "Test R²": [
            0.952640,
            0.951507,
            0.948551,
        ],
        "MSE": [
            0.407153,
            0.416890,
            0.442310,
        ],
        "RMSE": [
            0.638086,
            0.645670,
            0.665064,
        ],
        "MAE": [
            0.460183,
            0.457341,
            0.476359,
        ],
    })

    charts = {}

    # 1. Before / After R²
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    bars = ax.bar(
        before_after["Stage"],
        before_after["R²"],
    )
    ax.set_ylim(0.93, 0.96)
    ax.set_ylabel("R²")
    ax.set_title("Before vs After: R² Improvement")

    for bar, value in zip(bars, before_after["R²"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.001,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    charts["before_after_r2"] = fig_to_base64(fig)

    # 2. Before / After Error metrics
    x = np.arange(len(before_after))
    width = 0.24

    fig, ax = plt.subplots(figsize=(6.2, 3.4))

    ax.bar(
        x - width,
        before_after["MSE"],
        width,
        label="MSE",
    )

    ax.bar(
        x,
        before_after["RMSE"],
        width,
        label="RMSE",
    )

    ax.bar(
        x + width,
        before_after["MAE"],
        width,
        label="MAE",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(before_after["Stage"])
    ax.set_ylabel("Error")
    ax.set_title("Before vs After: Error Reduction")
    ax.legend()

    fig.tight_layout()
    charts["before_after_errors"] = fig_to_base64(fig)

    # 3. Tuned candidate Test R²
    fig, ax = plt.subplots(figsize=(6.0, 3.2))

    bars = ax.bar(
        tuned_models["Model"],
        tuned_models["Test R²"],
    )

    ax.set_ylim(0.93, 0.96)
    ax.set_ylabel("Test R²")
    ax.set_title("Tuned Model Test R²")

    for bar, value in zip(bars, tuned_models["Test R²"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.001,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    charts["tuned_r2"] = fig_to_base64(fig)

    # 4. Tuned candidate CV R²
    fig, ax = plt.subplots(figsize=(6.0, 3.2))

    bars = ax.bar(
        tuned_models["Model"],
        tuned_models["CV R²"],
    )

    ax.set_ylim(0.92, 0.96)
    ax.set_ylabel("CV R²")
    ax.set_title("RandomizedSearchCV Mean R²")

    for bar, value in zip(bars, tuned_models["CV R²"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.001,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    charts["cv_r2"] = fig_to_base64(fig)

    # 개선량
    initial = before_after.iloc[0]
    final = before_after.iloc[1]

    improvement = {
        "r2_abs": float(final["R²"] - initial["R²"]),
        "r2_pct": float(
            (final["R²"] - initial["R²"]) / initial["R²"] * 100
        ),
        "mse_pct": float(
            (initial["MSE"] - final["MSE"]) / initial["MSE"] * 100
        ),
        "rmse_pct": float(
            (initial["RMSE"] - final["RMSE"]) / initial["RMSE"] * 100
        ),
        "mae_pct": float(
            (initial["MAE"] - final["MAE"]) / initial["MAE"] * 100
        ),
    }

    tuning_steps = [
        {
            "step": "1",
            "title": "기준 모델 설정",
            "detail": "초기 Random Forest 성능을 Baseline으로 설정",
        },
        {
            "step": "2",
            "title": "후보 모델 확장",
            "detail": "Extra Trees / Random Forest / XGBoost 비교",
        },
        {
            "step": "3",
            "title": "RandomizedSearchCV",
            "detail": "모델별 8개 후보 조합 × 3-Fold CV = 24 fits",
        },
        {
            "step": "4",
            "title": "최적 파라미터 탐색",
            "detail": "각 모델의 Best Parameters 자동 선택",
        },
        {
            "step": "5",
            "title": "Test 성능 검증",
            "detail": "R² / MSE / RMSE / MAE를 동일 Test set에서 비교",
        },
        {
            "step": "6",
            "title": "최종 모델 선정",
            "detail": "전체 성능 기준 XGBoost를 최종 모델로 선정",
        },
    ]

    xgb_params = [
        ("n_estimators", 700),
        ("max_depth", 6),
        ("learning_rate", 0.08),
        ("subsample", 0.9),
        ("colsample_bytree", 1.0),
        ("reg_lambda", 4),
    ]

    tuned_rows = []
    for _, r in tuned_models.iterrows():
        tuned_rows.append({
            "model": r["Model"],
            "cv_r2": f'{r["CV R²"]:.4f}',
            "test_r2": f'{r["Test R²"]:.4f}',
            "mse": f'{r["MSE"]:.4f}',
            "rmse": f'{r["RMSE"]:.4f}',
            "mae": f'{r["MAE"]:.4f}',
        })

    return render_template(
        "tuning.html",
        active="tuning",
        charts=charts,
        improvement=improvement,
        tuning_steps=tuning_steps,
        xgb_params=xgb_params,
        tuned_rows=tuned_rows,
    )


@app.route("/models")
def models():
    """
    RandomizedSearchCV를 적용한 상위 3개 모델의 실제 결과를 시각화합니다.
    동일한 Train/Test split에서 Extra Trees, Random Forest, XGBoost를 비교합니다.
    """

    model_results = pd.DataFrame({
        "Model": [
            "XGBoost",
            "Extra Trees",
            "Random Forest",
        ],
        "CV R²": [
            0.945575,
            0.943140,
            0.941207,
        ],
        "Test R²": [
            0.952640,
            0.951507,
            0.948551,
        ],
        "MSE": [
            0.407153,
            0.416890,
            0.442310,
        ],
        "RMSE": [
            0.638086,
            0.645670,
            0.665064,
        ],
        "MAE": [
            0.460183,
            0.457341,
            0.476359,
        ],
    })

    best_params = {
        "XGBoost": {
            "n_estimators": 700,
            "max_depth": 6,
            "learning_rate": 0.08,
            "subsample": 0.9,
            "colsample_bytree": 1.0,
            "reg_lambda": 4,
        },
        "Extra Trees": {
            "n_estimators": 300,
            "min_samples_split": 6,
            "min_samples_leaf": 1,
            "max_features": 1.0,
            "max_depth": "None",
        },
        "Random Forest": {
            "n_estimators": 300,
            "min_samples_split": 6,
            "min_samples_leaf": 1,
            "max_features": 1.0,
            "max_depth": "None",
        },
    }

    charts = {}

    # -------------------------------------------------
    # 1. CV R² vs Test R²
    # -------------------------------------------------
    x = np.arange(len(model_results))
    width = 0.34

    fig, ax = plt.subplots(figsize=(6.4, 3.4))

    bars1 = ax.bar(
        x - width / 2,
        model_results["CV R²"],
        width,
        label="CV R²",
    )

    bars2 = ax.bar(
        x + width / 2,
        model_results["Test R²"],
        width,
        label="Test R²",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(model_results["Model"])
    ax.set_ylim(0.92, 0.965)
    ax.set_ylabel("R²")
    ax.set_title("CV R² vs Test R²")
    ax.legend()

    for bars in (bars1, bars2):
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.001,
                f"{value:.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    charts["r2"] = fig_to_base64(fig)

    # -------------------------------------------------
    # 2. MSE
    # -------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 3.4))

    bars = ax.bar(
        model_results["Model"],
        model_results["MSE"],
    )

    ax.set_ylabel("MSE")
    ax.set_title("MSE Comparison")

    for bar, value in zip(bars, model_results["MSE"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.004,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    charts["mse"] = fig_to_base64(fig)

    # -------------------------------------------------
    # 3. RMSE / MAE
    # -------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 3.4))

    bars1 = ax.bar(
        x - width / 2,
        model_results["RMSE"],
        width,
        label="RMSE",
    )

    bars2 = ax.bar(
        x + width / 2,
        model_results["MAE"],
        width,
        label="MAE",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(model_results["Model"])
    ax.set_ylabel("Error")
    ax.set_title("RMSE / MAE Comparison")
    ax.legend()

    for bars in (bars1, bars2):
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.006,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    charts["errors"] = fig_to_base64(fig)

    # -------------------------------------------------
    # 4. Random Forest 대비 개선량
    # -------------------------------------------------
    baseline = model_results.loc[
        model_results["Model"] == "Random Forest"
    ].iloc[0]

    xgb = model_results.loc[
        model_results["Model"] == "XGBoost"
    ].iloc[0]

    improvement = {
        "r2": float(xgb["Test R²"] - baseline["Test R²"]),
        "mse_pct": float(
            (baseline["MSE"] - xgb["MSE"]) / baseline["MSE"] * 100
        ),
        "rmse_pct": float(
            (baseline["RMSE"] - xgb["RMSE"]) / baseline["RMSE"] * 100
        ),
        "mae_pct": float(
            (baseline["MAE"] - xgb["MAE"]) / baseline["MAE"] * 100
        ),
    }

    result_rows = []

    for _, r in model_results.iterrows():
        result_rows.append({
            "model": r["Model"],
            "cv_r2": f'{r["CV R²"]:.4f}',
            "test_r2": f'{r["Test R²"]:.4f}',
            "mse": f'{r["MSE"]:.4f}',
            "rmse": f'{r["RMSE"]:.4f}',
            "mae": f'{r["MAE"]:.4f}',
        })

    param_rows = []

    for model_name, params in best_params.items():
        for parameter, value in params.items():
            param_rows.append({
                "model": model_name,
                "parameter": parameter,
                "value": value,
            })

    return render_template(
        "models.html",
        active="models",
        result_rows=result_rows,
        charts=charts,
        param_rows=param_rows,
        improvement=improvement,
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """
    PPT 16-E와 동일한 Flask 예측 흐름:
    4개 Feature 입력 → XGBoost 예측 → 실제값 입력 → Residual 비교

    Model Year는 추가 재튜닝 결과 성능 개선이 없어 최종 예측 입력에서 제외합니다.
    """
    result = None

    form_values = {
        "engine_size": float(
            df["Engine Size(L)"].median()
        ),
        "fuel_type": sorted(
            df["Fuel Type"].dropna().unique()
        )[0],
        "vehicle_class": sorted(
            df["Vehicle Class"].dropna().unique()
        )[0],
        "transmission": sorted(
            df["Transmission"].dropna().unique()
        )[0],
        "actual_consumption": "",
    }

    if request.method == "POST":
        form_values["engine_size"] = float(
            request.form["engine_size"]
        )
        form_values["fuel_type"] = request.form["fuel_type"]
        form_values["vehicle_class"] = request.form["vehicle_class"]
        form_values["transmission"] = request.form["transmission"]

        actual_raw = request.form.get(
            "actual_consumption", ""
        ).strip()
        form_values["actual_consumption"] = actual_raw

        # -------------------------------------------------
        # 최종 4-Feature XGBoost 입력
        # -------------------------------------------------
        input_df = pd.DataFrame([{
            "Engine Size(L)": form_values["engine_size"],
            "Fuel Type": form_values["fuel_type"],
            "Vehicle Class": form_values["vehicle_class"],
            "Transmission": form_values["transmission"],
        }])

        pred = float(
            final_model.predict(input_df)[0]
        )

        mean_value = float(df[TARGET].mean())
        q33 = float(df[TARGET].quantile(0.33))
        q67 = float(df[TARGET].quantile(0.67))

        if pred < q33:
            level = "낮은 연료 소비 구간"
            level_class = "success"
        elif pred < q67:
            level = "중간 연료 소비 구간"
            level_class = "info"
        else:
            level = "높은 연료 소비 구간"
            level_class = "warning"

        result = {
            "prediction": round(pred, 2),
            "mean": round(mean_value, 2),
            "difference": round(pred - mean_value, 2),
            "level": level,
            "level_class": level_class,

            "actual": None,
            "residual": None,
            "absolute_error": None,
            "error_percent": None,
            "comparison_message": None,
            "comparison_class": None,
            "residual_status": None,
            "residual_threshold": HIGH_RESIDUAL_THRESHOLD,
        }

        # -------------------------------------------------
        # 실제값이 입력된 경우 Residual 비교
        # Residual = Actual - Predicted
        # -------------------------------------------------
        if actual_raw:
            actual = float(actual_raw)
            residual = actual - pred
            absolute_error = abs(residual)

            error_percent = (
                absolute_error / actual * 100
                if actual != 0
                else None
            )

            if residual >= HIGH_RESIDUAL_THRESHOLD:
                residual_status = "상위 5% 고잔차 이상징후 후보"
                comparison_message = (
                    f"실제 연료 소비량이 예측값보다 "
                    f"{residual:.2f} L/100km 높습니다. "
                    f"PPT에서 사용한 상위 5% 기준 "
                    f"{HIGH_RESIDUAL_THRESHOLD:.2f} L/100km를 넘어 "
                    "효율 저하 또는 이상징후 후보로 추가 점검할 수 있습니다."
                )
                comparison_class = "warning"

            elif residual > 0:
                residual_status = "예측값보다 높은 소비"
                comparison_message = (
                    f"실제 연료 소비량이 예측값보다 "
                    f"{residual:.2f} L/100km 높지만, "
                    f"상위 5% 고잔차 기준 "
                    f"{HIGH_RESIDUAL_THRESHOLD:.2f} L/100km 미만입니다."
                )
                comparison_class = "info"

            elif residual < 0:
                residual_status = "예측값보다 낮은 소비"
                comparison_message = (
                    f"실제 연료 소비량이 예측값보다 "
                    f"{abs(residual):.2f} L/100km 낮습니다."
                )
                comparison_class = "success"

            else:
                residual_status = "예측값과 동일"
                comparison_message = "실제값과 예측값이 동일합니다."
                comparison_class = "success"

            result.update({
                "actual": round(actual, 2),
                "residual": round(residual, 2),
                "absolute_error": round(absolute_error, 2),
                "error_percent": (
                    round(error_percent, 2)
                    if error_percent is not None
                    else None
                ),
                "comparison_message": comparison_message,
                "comparison_class": comparison_class,
                "residual_status": residual_status,
            })

    fuel_type_options = [
        {
            "code": code,
            "label": fuel_type_display_name(code),
        }
        for code in sorted(
            df["Fuel Type"].dropna().unique()
        )
    ]

    transmission_options = [
        {
            "code": code,
            "label": transmission_display_name(code),
        }
        for code in sorted(
            df["Transmission"].dropna().unique()
        )
    ]

    vehicle_class_options = [
        {
            "code": code,
            "label": vehicle_class_display_name(code),
        }
        for code in sorted(
            df["Vehicle Class"].dropna().unique()
        )
    ]

    return render_template(
        "predict.html",
        active="predict",
        result=result,
        form_values=form_values,
        engine_min=float(df["Engine Size(L)"].min()),
        engine_max=float(df["Engine Size(L)"].max()),
        fuel_types=fuel_type_options,
        vehicle_classes=vehicle_class_options,
        transmissions=transmission_options,
        final_model_name="4-Feature Tuned XGBoost",
        residual_threshold=HIGH_RESIDUAL_THRESHOLD,
    )


@app.route("/industry")
def industry():
    return render_template(
        "industry.html",
        active="industry",
    )


if __name__ == "__main__":
    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000,
    )
