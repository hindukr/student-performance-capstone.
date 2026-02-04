import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load dataset (StudentsPerformance.csv must be in same folder)
df = pd.read_csv("StudentsPerformance.csv")

print("First 5 rows:")
print(df.head())
print("\nInfo:")
print(df.info())
print("\nDescribe:")
print(df.describe())

# 2. Create pass/fail label based on average of three scores
df['average_score'] = df[['math score', 'reading score', 'writing score']].mean(axis=1)
df['pass'] = (df['average_score'] >= 50).astype(int)
print("\nPass value counts:")
print(df['pass'].value_counts())

# 3. Select features and target
features = ['math score', 'reading score', 'writing score']
X = df[features]
y = df['pass']

# 4. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTrain shape:", X_train.shape, "Test shape:", X_test.shape)

# 5. Train Logistic Regression model
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)

# 6. Predictions and evaluation
y_pred = log_reg.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))

import seaborn as sns
import matplotlib.pyplot as plt

# 7. Histogram of scores
plt.figure(figsize=(10, 4))
sns.histplot(df['average_score'], bins=20, kde=True)
plt.title("Distribution of Average Score")
plt.xlabel("Average Score")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# 8. Boxplots of scores by gender
plt.figure(figsize=(10, 4))
sns.boxplot(x='gender', y='average_score', data=df)
plt.title("Average Score by Gender")
plt.tight_layout()
plt.show()

from sklearn.neighbors import KNeighborsClassifier

# 9. KNN model for comparison
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)

print("\nKNN Accuracy:", accuracy_score(y_test, y_pred_knn))
print("\nKNN Confusion matrix:\n", confusion_matrix(y_test, y_pred_knn))

# 10. Error analysis for Logistic Regression
# Find rows where prediction != actual
misclassified_idx = X_test.index[y_test != y_pred]
misclassified = df.loc[misclassified_idx, ['math score', 'reading score', 'writing score', 'average_score', 'pass']]

print("\nSome misclassified examples (LogReg):")
print(misclassified.head())

from sklearn.preprocessing import StandardScaler

# 11. Feature scaling for KNN
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn_scaled = KNeighborsClassifier(n_neighbors=5)
knn_scaled.fit(X_train_scaled, y_train)
y_pred_knn_scaled = knn_scaled.predict(X_test_scaled)

print("\nKNN (with scaling) Accuracy:", accuracy_score(y_test, y_pred_knn_scaled))
print("\nKNN (with scaling) Confusion matrix:\n", confusion_matrix(y_test, y_pred_knn_scaled))




import seaborn as sns
import matplotlib.pyplot as plt

# 7. Correlation heatmap between scores
plt.figure(figsize=(6, 4))
corr = df[['math score', 'reading score', 'writing score']].corr()
sns.heatmap(corr, annot=True, cmap='Blues')
plt.title("Correlation Between Scores")
plt.tight_layout()
plt.show()

# 8. Average score by gender
plt.figure(figsize=(6, 4))
sns.barplot(x='gender', y='average_score', data=df, estimator='mean')
plt.title("Average Score by Gender")
plt.tight_layout()
plt.show()

# 9. Average score by test preparation course
plt.figure(figsize=(6, 4))
sns.barplot(x='test preparation course', y='average_score', data=df, estimator='mean')
plt.title("Average Score by Test Preparation Course")
plt.tight_layout()
plt.show()
