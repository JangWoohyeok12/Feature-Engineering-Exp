from ucimlrepo import fetch_ucirepo 
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, MinMaxScaler, StandardScaler, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def add_derived_features(data):
    ## 원본 표 복사
    result = data.copy()

    ## 원래 나이를 연령대로 묶기
    result["age_group"] = pd.cut(
        result["age"],
        bins=[0, 20, 30, 40, 50, 60, 70, float("inf")],
        labels=["under_20", "20s", "30s", "40s", "50s", "60s", "70_plus"],
        right=False,
    )

    ## 소득 증가 또는 손실 기록이 있으면 1, 둘 다 0이면 0
    result["has_capital_activity"] = (
        (result["capital-gain"] > 0) | (result["capital-loss"] > 0)
    ).astype("int64")

    return result


## Step 01.
## Adult Income Dataset 가져오기
adult = fetch_ucirepo(id=2) 
x = adult.data.features 
y = adult.data.targets

## 데이터 shape 출력
print("** 데이터 구조 **")
print("전체 데이터 shape", adult.data.original.shape)
print("입력 x shape", x.shape)
print("정답 y shape", y.shape)

## 타겟을 각각 0과 1로 변환
income = y["income"].str.strip().str.rstrip(".")
y_binary = income.map({"<=50K": 0, ">50K": 1}).astype("int64")

## ? 값을 NAN으로 변경
x = x.replace("?", float("nan"))

## 학습 데이터 80% | 테스트 데이터 20% 
x_train, x_test, y_train, y_test = train_test_split(
    x, y_binary, test_size=0.2, random_state=42, stratify=y_binary
)
print("\n** Train & Test 데이터 구조 **")
print("Train 데이터", x_train.shape, y_train.shape)
print("테스트 데이터", x_test.shape, y_test.shape)


## Step 02.
## 결측치 분석
## 결측치 비율 분석
## 결측치 개수 파악
missing_count = x_train.isna().sum()
## 결측치 비율 계산
missing_rate = missing_count / len(x_train) * 100

missing_summary = pd.DataFrame({
    "결측 건수": missing_count,
    "결측률 (%)": missing_rate.round(2)
})

print("\n** Train 데이터의 칼럼별 결측치 **")
print(missing_summary.sort_values("결측 건수", ascending=False))

## 이상치 탐색
## Train 데이터에서 주당 근무 시간 선택
hours = x_train["hours-per-week"]

## 25% 지점과 75% 지점의 차이로 가운데 50%의 범위를 구함
q1 = hours.quantile(0.25)
q3 = hours.quantile(0.75)
iqr = q3 - q1

## 박스 양쪽으로 IQR의 1.5배만큼 넓혀 이상치 후보 기준을 정함
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

outlier_mask = (hours < lower) | (hours > upper)
print("\n** 이상치 탐색 **")
print("이상치 건수", outlier_mask.sum())

## Boxplot으로 이상치 시각화
plt.boxplot(hours.dropna())
plt.title("Weekly Work Hours")
plt.ylabel("Hours per week")
plt.tight_layout()
plt.savefig("hours_boxplot.png", dpi=200)
plt.show()

## 변수 분포 시각화
## Train 데이터에서 나이 열을 선택
ages = x_train["age"]

## 5살 구간으로 나눠 빈도 표시
plt.figure(figsize=(8, 5))
plt.hist(ages.dropna(), bins=range(15, 96, 5), edgecolor="black")

plt.title("Age Distribution")
plt.xlabel("Age (years)")
plt.ylabel("Numer of People")
plt.tight_layout()
plt.savefig("age_histogram.png", dpi=200)
plt.show()

## 상관관계 분석
## Train 데이터에서 수치형 입력 변수만 선택
numeric_features = x_train.select_dtypes(include="number")

## 같은 사람의 정답을 붙여 표 생성
correlation_data = numeric_features.assign(income=y_train)

## 두 변수씩 짝지어 피어슨 상관계수를 계산
correlation_matrix = correlation_data.corr(method="pearson")

plt.figure(figsize=(9, 7))
sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1, 
    vmax=1
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=200)
plt.show()

## 타겟 변수 분포 확인
## 그래프에 표시할 소득 구간 이름과 순서
income_labels = y_train.map({0: "<=50K", 1: ">50K"})
income_order = ["<=50K", ">50K"]

## 각 소득 구간의 건수와 비율을 계산
income_count = income_labels.value_counts().reindex(income_order)
income_rate = income_count / len(y_train) * 100

income_summary = pd.DataFrame({
    "건수": income_count,
    "비욜(%)": income_rate.round(2)
})
print("\n** Train 데이터의 소득 구간별 분포 **")
print(income_summary)

## 각 소득 구간의 사람 수를 막대 높이로 표시
plt.figure(figsize=(7, 5))
sns.countplot(x=income_labels, order=income_order, color="steelblue")
plt.title("Income Class Distribution")
plt.xlabel("Annual income (USD)")
plt.ylabel("Number of People")
plt.tight_layout()
plt.savefig("income_countplot.png", dpi=200)
plt.show()


## Step 03-1.
## 결측치 처리 비교
## EDA에서 결측값이 발견된 세 범주형 열을 선택
missing_columns = ["occupation", "workclass", "native-country"]

## Most Frequent
mode_imputer = SimpleImputer(strategy="most_frequent")

x_train_mode = x_train.copy()
x_train_mode[missing_columns] = mode_imputer.fit_transform(
    x_train[missing_columns]
)

## Drop NA
x_train_drop = x_train.dropna()
y_train_drop = y_train.loc[x_train_drop.index]

## 각 열에서 어떤 값으로 채웠는지 확인
print("\n** 칼럼별 최빈값 **")
print(pd.Series(mode_imputer.statistics_, index=missing_columns))

## 두 방법을 적용한 뒤 학습에 사용할 행 수를 비교
print("\n** 결측치 처리 비교 **")
print("원본 Train 행의 수", len(x_train))
print("최빈값 대체 후 행의 수", len(x_train_mode))
print("Drop NA 후 입력 정답 행의 수", len(x_train_drop), len(y_train_drop))
print("Drop NA로 제거된 행의 수", len(x_train) - len(x_train_drop))


## Step 03-2
## 범주형 인코딩 비교
## 최빈값으로 결측을 채운 Train 데이터에서 범주형 열만 선택
categorical_data = x_train_mode.select_dtypes(exclude="number")

## Ordinal Encoding
ordinal_encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value", 
    unknown_value=-1
)
ordinal_features = ordinal_encoder.fit_transform(categorical_data)

## One-hot Encoding
onehot_encoder = OneHotEncoder(handle_unknown="ignore")
onehot_features = onehot_encoder.fit_transform(categorical_data)

print("\n** 범주형 인코딩 비교 **")
print("인코딩 전 범주형 데이터", categorical_data.shape)
print("Label Encoding 후", ordinal_features.shape)
print("One-hot Encoding 후", onehot_features.shape)

## Step 03-3
## 스케일링 비교
## Train 데이터에서 수치형 열만 선택
numeric_train = x_train_mode.select_dtypes(include="number")

## 같은 수치형 데이터에 두 가지 스케일링을 적용 
standard_scaler = StandardScaler()
minmax_scaler = MinMaxScaler()

standard_values = standard_scaler.fit_transform(numeric_train)
minmax_values = minmax_scaler.fit_transform(numeric_train)

## age 열 찾기
age_index = numeric_train.columns.get_loc("age")

## 같은 사람의 원래 나이와 변환된 값을 나란히 확인
age_comparison = pd.DataFrame({
    "원래 나이": numeric_train["age"],
    "StandardScaler": standard_values[:, age_index],
    "MinMaxScaler" : minmax_values[:, age_index]
})

print("\n** 나이 스케일링 비교 **")
print(age_comparison.head().round(3))

## Step 03-4
## 파생 변수 생성
x_train_derived = add_derived_features(x_train)
x_test_derived = add_derived_features(x_test)

print("\n** 파생 변수 생성 **")
print("파생 변수 추가 후 Train 데이터", x_train_derived.shape)
print("파생 변수 추가 후 테스트 데이터", x_test_derived.shape)


## Step 04.
## 변수 선택
numeric_columns = x_train_derived.select_dtypes(include="number").columns
categorical_columns = x_train_derived.select_dtypes(exclude="number").columns

numeric_pipline = Pipeline([
    ("impute", SimpleImputer(strategy="mean")),
    ("scale", StandardScaler())
])

categorical_pipline = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore"))
])

exp1_preprocessor = ColumnTransformer([
    ("num", numeric_pipline, numeric_columns),
    ("cat", categorical_pipline, categorical_columns)
])

model = Pipeline([
    ("preprocess", exp1_preprocessor),
    ("select", "passthrough"),
    ("model", LogisticRegression(max_iter=1000))
])

## Train 데이터를 3개로 나누어 돌아가며 검증에 사용
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

## 선택 전에는 전처리한 전체 특성 사용
before_scores = cross_val_score(
    model, x_train_derived, y_train, cv=cv, scoring="f1"
)

## 선택 후에는 나머지는 상위 10개만 사용
model.set_params(select=SelectKBest(score_func=f_classif, k=10))
after_score = cross_val_score(
    model, x_train_derived, y_train, cv=cv, scoring="f1"
)

print("\n** 변수 선택 전후 비교 **")
print("선택 전 평균 F1", round(before_scores.mean(), 4))
print("선택 후 평균 F1", round(after_score.mean(), 4))

## 전체 Train 데이터를 다시 학습해 최종 선택된 특성 이름 확인
model.fit(x_train_derived, y_train)
print("\n** 선택된 특성 10개 **")
print(model[:-1].get_feature_names_out())
print()


## Step 05
## 모델 학습 및 평가
classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

## Base
original_numeric_columns = x_train.select_dtypes(include="number").columns
base_preprocessor = ColumnTransformer([
    ("num", "passthrough", original_numeric_columns),
])

## Exp-2
exp2_preprocessor = clone(exp1_preprocessor).set_params(
    num__impute__strategy="median",
    num__scale=MinMaxScaler(),
    cat__encode=OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1
    ),
)

## Exp-3
exp3_preprocessor = clone(exp1_preprocessor).set_params(
    num__impute__strategy="most_frequent",
    num__scale=RobustScaler(),
)

## 각 실험에 사용할 전처리와 변수 선택 단계
experiments = {
    "Base": (base_preprocessor, "passthrough"),
    "Exp-1": (exp1_preprocessor, "passthrough"),
    "Exp-2": (exp2_preprocessor, SelectKBest(score_func=f_classif, k=10)),
    "Exp-3": (exp3_preprocessor, SelectKBest(score_func=f_classif, k=10)),
}

results = []

## 실험 실행
for experiment_name, (preprocessor, selector) in experiments.items():
    for model_name, classifier in classifiers.items():
        experiment_model = clone(Pipeline([
            ("preprocess", preprocessor),
            ("select", selector),
            ("model", classifier),
        ]))

        print(f"{experiment_name} / {model_name} 학습 중", flush=True)
        experiment_model.fit(x_train_derived, y_train)

        predictions = experiment_model.predict(x_test_derived)
        positive_probabilities = experiment_model.predict_proba(
            x_test_derived
        )[:, 1]

        results.append({
            "실험": experiment_name,
            "모델": model_name,
            "특성 수": len(experiment_model[:-1].get_feature_names_out()),
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1": f1_score(y_test, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, positive_probabilities),
        })

experiment_results = pd.DataFrame(results)
print("\n실험별 모델 성능 비교")
print(experiment_results.round(4).to_string(index=False))