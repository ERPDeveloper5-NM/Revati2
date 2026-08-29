# ============================================================
# TELCO CUSTOMER CHURN - MODEL TRAINING
# ============================================================

import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

DATA_FILE = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_FILE = MODEL_DIR / "telco_churn_model.pkl"


# ============================================================
# CREATE MODEL FOLDER
# ============================================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 70)
print("TELCO CUSTOMER CHURN MODEL TRAINING")
print("=" * 70)


# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading dataset:")
print(DATA_FILE)

if not DATA_FILE.exists():

    print("\nERROR: Dataset file not found!")
    print("Expected file:")
    print(DATA_FILE)
    print("\nPlease check the data folder.")

    raise SystemExit


df = pd.read_csv(DATA_FILE)


print("\nDataset loaded successfully.")

print("\nDataset Shape:")
print(df.shape)


# ============================================================
# DATASET INFORMATION
# ============================================================

print("\nFirst 5 Records:")
print(df.head())


print("\nDataset Information:")
print(df.info())


print("\nMissing Values:")
print(df.isnull().sum())


# ============================================================
# DATA CLEANING
# ============================================================

# Remove customer ID because it is not useful for prediction

if "customerID" in df.columns:

    df = df.drop(columns=["customerID"])


# Convert TotalCharges to numeric

if "TotalCharges" in df.columns:

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )


# Remove missing rows

df = df.dropna()


print("\nAfter Cleaning:")
print(df.shape)


# ============================================================
# TARGET VARIABLE
# ============================================================

TARGET = "Churn"


if TARGET not in df.columns:

    print("\nERROR: Target column 'Churn' not found.")

    print("\nAvailable columns:")
    print(df.columns.tolist())

    raise SystemExit


X = df.drop(columns=[TARGET])

y = df[TARGET]


# Convert target

y = y.map({
    "Yes": 1,
    "No": 0
})


print("\nTarget Distribution:")
print(y.value_counts())


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\nTraining Records:", len(X_train))
print("Testing Records :", len(X_test))


# ============================================================
# IDENTIFY FEATURES
# ============================================================

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()


numerical_features = X.select_dtypes(
    exclude=["object"]
).columns.tolist()


print("\nCategorical Features:")
print(categorical_features)


print("\nNumerical Features:")
print(numerical_features)


# ============================================================
# PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(

    transformers=[

        (
            "num",
            StandardScaler(),
            numerical_features
        ),

        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )

    ]
)


# ============================================================
# MULTIPLE MODELS
# ============================================================

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

    "Decision Tree":
        DecisionTreeClassifier(
            max_depth=6,
            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42
        ),

    "Gradient Boosting":
        GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )
}


# ============================================================
# MODEL TRAINING
# ============================================================

results = {}

trained_models = {}


print("\n")
print("=" * 70)
print("TRAINING MULTIPLE MODELS")
print("=" * 70)


for name, algorithm in models.items():

    print(f"\nTraining: {name}")

    pipeline = Pipeline(

        steps=[

            (
                "preprocessing",
                preprocessor
            ),

            (
                "model",
                algorithm
            )

        ]

    )


    # Train model

    pipeline.fit(
        X_train,
        y_train
    )


    # Prediction

    y_pred = pipeline.predict(
        X_test
    )


    # Metrics

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )


    results[name] = {

        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1

    }


    trained_models[name] = pipeline


    print(f"Accuracy : {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall   : {recall:.2%}")
    print(f"F1 Score : {f1:.2%}")


# ============================================================
# MODEL COMPARISON
# ============================================================

print("\n")
print("=" * 70)
print("MODEL COMPARISON")
print("=" * 70)


results_df = pd.DataFrame(results).T

print(
    results_df.round(4)
)


# ============================================================
# SELECT BEST MODEL
# ============================================================

best_model_name = results_df[
    "F1 Score"
].idxmax()


best_model = trained_models[
    best_model_name
]


print("\n")
print("=" * 70)
print("BEST MODEL")
print("=" * 70)


print(
    f"\nBest Model: {best_model_name}"
)

print(
    f"Accuracy: "
    f"{results_df.loc[best_model_name, 'Accuracy']:.2%}"
)

print(
    f"Precision: "
    f"{results_df.loc[best_model_name, 'Precision']:.2%}"
)

print(
    f"Recall: "
    f"{results_df.loc[best_model_name, 'Recall']:.2%}"
)

print(
    f"F1 Score: "
    f"{results_df.loc[best_model_name, 'F1 Score']:.2%}"
)


# ============================================================
# FINAL EVALUATION
# ============================================================

final_prediction = best_model.predict(
    X_test
)


print("\n")
print("=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)


print(
    classification_report(
        y_test,
        final_prediction,
        target_names=[
            "No Churn",
            "Churn"
        ]
    )
)


print("\n")
print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)


print(
    confusion_matrix(
        y_test,
        final_prediction
    )
)


# ============================================================
# SAVE PICKLE MODEL
# ============================================================

joblib.dump(
    best_model,
    MODEL_FILE
)


print("\n")
print("=" * 70)
print("PICKLE MODEL CREATED SUCCESSFULLY")
print("=" * 70)


print("\nModel:")
print(best_model_name)

print("\nPickle file:")
print(MODEL_FILE)

print("\nFile exists:")
print(MODEL_FILE.exists())

print("\nTraining completed successfully.")