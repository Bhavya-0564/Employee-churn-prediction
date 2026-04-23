import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Load dataset
df = pd.read_csv("employee.csv")

# 🔍 Select only required features (must match app.py)
selected_features = [
    "Age",
    "JobRole",
    "Department",
    "MonthlyIncome",
    "YearsAtCompany",
    "OverTime",
    "JobSatisfaction",
    "Attrition"
]

df = df[selected_features]

# 🔍 Check missing values
if df.isnull().sum().any():
    df = df.dropna()

# Encode categorical columns
le_dict = {}
categorical_cols = ["JobRole", "Department", "OverTime"]

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# Features and target
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

# 🔥 Check class distribution
print("\nClass Distribution:\n", y.value_counts())

# Split data (VERY IMPORTANT)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model (improved settings)
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight='balanced',
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)

print("\nModel Performance:\n")
print(classification_report(y_test, y_pred))

# Save model and encoders
joblib.dump(model, "model.pkl")
joblib.dump(le_dict, "encoders.pkl")
joblib.dump(X.columns.tolist(), "features.pkl")

print("\n✅ Model trained and saved successfully!")