from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pandas as pd

# Dataset column names
columns = [
    "checking_account",
    "duration",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings",
    "employment",
    "installment_rate",
    "personal_status",
    "other_debtors",
    "residence_since",
    "property",
    "age",
    "other_installment_plans",
    "housing",
    "existing_credits",
    "job",
    "dependents",
    "telephone",
    "foreign_worker",
    "credit_risk"
]

# Load dataset
df = pd.read_csv(
    "dataset/german.data",
    sep=r"\s+",
    header=None,
    names=columns
)

# Display first five records
print("\nFIRST FIVE RECORDS:")
print(df.head())

# Dataset information
print("\nDATASET INFORMATION:")
print(df.info())

# Dataset dimensions
print("\nDATASET SHAPE:")
print(df.shape)

# Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDATASET LOADED SUCCESSFULLY!")

# ==========================================
# STEP 6: DATA PREPROCESSING
# ==========================================

print("\n========== DATA PREPROCESSING ==========")

# 1. Separate target variable
# 1 = Good Credit, 2 = Bad Credit
# Convert: 0 = Good Credit, 1 = Bad Credit

y = df["credit_risk"].map({
    1: 0,
    2: 1
})

# 2. Separate input features
X = df.drop(columns=["credit_risk", "credit_risk_label"])

# 3. Identify categorical and numerical columns
categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

print("\nCategorical Features:")
print(categorical_features)

print("\nNumerical Features:")
print(numerical_features)

# 4. Create preprocessing transformers
numerical_transformer = StandardScaler()

categorical_transformer = OneHotEncoder(
    handle_unknown="ignore"
)

# 5. Combine preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# 6. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 7. Display dataset dimensions
print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

print("\nDATA PREPROCESSING COMPLETED!")

# ==========================================
# STEP 7: MODEL TRAINING AND EVALUATION
# ==========================================

print("\n========== MODEL TRAINING ==========")

# Create models with preprocessing pipelines
models = {
    "Logistic Regression": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ]),

    "Random Forest": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ))
    ])
}

# Store evaluation results
results = []

# Train and evaluate each model
for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Predict probabilities for ROC-AUC
    y_prob = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)

    # Save results
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    })

    # Print results
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Good Credit", "Bad Credit"],
        zero_division=0
    ))

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))

# Compare model performance
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Select best model based on ROC-AUC
best_model_name = results_df.loc[
    results_df["ROC-AUC"].idxmax(), "Model"
]

best_model = models[best_model_name]

print("\nBEST MODEL:", best_model_name)
print("\nMODEL TRAINING COMPLETED!")

# ==========================================
# STEP 8: MODEL PERFORMANCE VISUALIZATION
# ==========================================

print("\n========== MODEL VISUALIZATION ==========")

# 1. Confusion Matrices
for model_name, model in models.items():

    y_pred = model.predict(X_test)

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["Good Credit", "Bad Credit"],
        cmap="Blues"
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")

    plt.savefig(
        f"graphs/{filename}_confusion_matrix.png"
    )
    plt.show()

# 2. ROC Curve Comparison
plt.figure(figsize=(8, 6))

for model_name, model in models.items():

    RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test,
        name=model_name
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("ROC Curve Comparison")
plt.tight_layout()
plt.savefig("graphs/roc_curve_comparison.png")
plt.show()

# 3. Model Accuracy Comparison
plt.figure(figsize=(8, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="Accuracy"
)

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("graphs/model_accuracy_comparison.png")
plt.show()

print("\nMODEL VISUALIZATION COMPLETED!")

