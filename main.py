import pandas as pd

# Load dataset
data = pd.read_csv("smart_parking_usage_occupancy_analytics.csv")

# -------------------------------
# STEP 1: Basic Understanding
# -------------------------------
print(data.head())
print(data.columns)
print(data.info())

# -------------------------------
# STEP 2: Data Preprocessing
# -------------------------------

# Convert date_time
data['date_time'] = pd.to_datetime(data['date_time'])

# Extract features
data['hour'] = data['date_time'].dt.hour
data['day'] = data['date_time'].dt.dayofweek  # 0 = Monday

# Additional features
data['entry'] = data['entry_count']
data['exit'] = data['exit_count']

# Target column (status)
data['status'] = data['occupancy_rate_percent'].apply(
    lambda x: 1 if x > 80 else 0
)

# -------------------------------
# STEP 3: Prepare ML Data
# -------------------------------

X = data[['hour', 'day', 'occupied_slots', 'entry', 'exit']]
y = data['status']

# -------------------------------
# STEP 4: Train Model
# -------------------------------

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = RandomForestClassifier(n_estimators=200, max_depth=10)

# Train
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# -------------------------------
# STEP 5: Make Prediction (Correct Way)
# -------------------------------

# Example input (change values if needed)
input_data = pd.DataFrame([[18, 2, 200, 50, 45]],
                          columns=['hour', 'day', 'occupied_slots', 'entry', 'exit'])

prediction = model.predict(input_data)

if prediction[0] == 1:
    print("Parking FULL")
else:
    print("Parking AVAILABLE")
import joblib
joblib.dump(model, "model.pkl")