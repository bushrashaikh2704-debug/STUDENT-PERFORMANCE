"""
Generate synthetic student dataset and train Logistic Regression model.
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import os

np.random.seed(42)
N = 500

attendance = np.random.uniform(30, 100, N)
internal_marks = np.random.uniform(10, 50, N)
previous_marks = np.random.uniform(20, 100, N)
study_hours = np.random.uniform(0, 40, N)
backlogs = np.random.choice([0, 1, 2, 3, 4, 5], N, p=[0.4, 0.25, 0.15, 0.1, 0.06, 0.04])

# Create a score that determines pass/fail
score = (
    0.25 * attendance +
    0.30 * (internal_marks * 2) +
    0.20 * previous_marks +
    0.15 * (study_hours * 2.5) +
    -8 * backlogs
)

noise = np.random.normal(0, 5, N)
score += noise

threshold = np.percentile(score, 35)
result = (score >= threshold).astype(int)

df = pd.DataFrame({
    'attendance': np.round(attendance, 1),
    'internal_marks': np.round(internal_marks, 1),
    'previous_marks': np.round(previous_marks, 1),
    'study_hours': np.round(study_hours, 1),
    'backlogs': backlogs,
    'result': result
})

os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

df.to_csv('data/student_data.csv', index=False)
print(f"Dataset created: {len(df)} records, {result.sum()} pass, {(1-result).sum()} fail")

# Train model
X = df[['attendance', 'internal_marks', 'previous_marks', 'study_hours', 'backlogs']]
y = df['result']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(random_state=42, max_iter=1000))
])

pipeline.fit(X_train, y_train)

train_acc = pipeline.score(X_train, y_train)
test_acc = pipeline.score(X_test, y_test)
print(f"Train accuracy: {train_acc:.2%}")
print(f"Test accuracy: {test_acc:.2%}")

joblib.dump(pipeline, 'models/student_model.pkl')
print("Model saved to models/student_model.pkl")
