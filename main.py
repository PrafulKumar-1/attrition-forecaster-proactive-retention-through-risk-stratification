import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Generate synthetic employee data
data = {
    'EmployeeID': range(1, 101),
    'Age': np.random.randint(22, 60, 100),
    'Department': np.random.choice(['Sales', 'Marketing', 'HR', 'IT'], 100),
    'DistanceFromHome': np.random.randint(1, 30, 100),
    'Education': np.random.choice([1, 2, 3, 4, 5], 100),
    'Gender': np.random.choice(['Male', 'Female'], 100),
    'JobSatisfaction': np.random.choice([1, 2, 3, 4], 100),
    'MonthlyIncome': np.random.randint(3000, 15000, 100),
    'NumCompaniesWorked': np.random.randint(0, 5, 100),
    'OverTime': np.random.choice(['Yes', 'No'], 100),
    'PerformanceRating': np.random.choice([3, 4], 100),
    'RelationshipSatisfaction': np.random.choice([1, 2, 3, 4], 100),
    'TotalWorkingYears': np.random.randint(1, 20, 100),
    'WorkLifeBalance': np.random.choice([1, 2, 3, 4], 100),
    'YearsAtCompany': np.random.randint(1, 10, 100),
    'Attrition': np.random.choice(['Yes', 'No'], 100, p=[0.2, 0.8]) # Simulate 20% attrition
}

df = pd.DataFrame(data)

# Preprocessing
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])
df['OverTime'] = le.fit_transform(df['OverTime'])
df['Department'] = le.fit_transform(df['Department'])
df['Attrition'] = le.fit_transform(df['Attrition'])

# Feature Scaling
numerical_features = ['Age', 'DistanceFromHome', 'Education', 'JobSatisfaction', 'MonthlyIncome',
                      'NumCompaniesWorked', 'PerformanceRating', 'RelationshipSatisfaction',
                      'TotalWorkingYears', 'WorkLifeBalance', 'YearsAtCompany']
scaler = StandardScaler()
df[numerical_features] = scaler.fit_transform(df[numerical_features])

# Split data
X = df.drop(['EmployeeID', 'Attrition'], axis=1)
y = df['Attrition']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# Feature Importance (using coefficients from Logistic Regression)
feature_importance = pd.DataFrame({'Feature': X.columns, 'Importance': model.coef_[0]})
feature_importance = feature_importance.sort_values('Importance', ascending=False)
print("\nFeature Importance:")
print(feature_importance)

# Example: Predict attrition risk for a new employee (hypothetical)
new_employee = pd.DataFrame({
    'Age': [0.5], # Scaled Age
    'Department': [1], # Scaled Department (e.g., Marketing)
    'DistanceFromHome': [-0.2], # Scaled Distance
    'Education': [0.1],
    'Gender': [1], # Male
    'JobSatisfaction': [0.8],
    'MonthlyIncome': [0.3],
    'NumCompaniesWorked': [-0.5],
    'OverTime': [1], # Yes
    'PerformanceRating': [1],
    'RelationshipSatisfaction': [0.2],
    'TotalWorkingYears': [0.6],
    'WorkLifeBalance': [-0.4],
    'YearsAtCompany': [0.1]
})

# Ensure the new employee data has the same columns as the training data
new_employee = new_employee[X.columns]

attrition_probability = model.predict_proba(new_employee)[:, 1]
print(f"\nAttrition Probability for New Employee: {attrition_probability[0]:.4f}")