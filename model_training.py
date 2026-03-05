import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn import tree
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("patient_data.csv")

# Define features and target
x = df.drop(['patient_id', 'outcome'], axis=1)
y = df['outcome']

# One-hot encode categorical features (no drop_first to align with app)
x = pd.get_dummies(x)

# Split into train/test
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Train Bagging model
clftree = tree.DecisionTreeClassifier()
bag_clf = BaggingClassifier(estimator=clftree, n_estimators=10, bootstrap=True, n_jobs=-1, random_state=10)
bag_clf.fit(x_train, y_train)

# Evaluate model
print("Training Accuracy:", accuracy_score(y_train, bag_clf.predict(x_train)))
print("Testing Accuracy:", accuracy_score(y_test, bag_clf.predict(x_test)))

# Save model
pickle.dump(bag_clf, open('bagging_model.pkl', 'wb'))
print("✅ Model saved as 'bagging_model.pkl'")
