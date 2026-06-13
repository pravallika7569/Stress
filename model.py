import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib
from xgboost import XGBClassifier   # ✅ XGBoost

# Generate synthetic stress data
def generate_stress_data(num_samples=50000):
    np.random.seed(42)
    
    data = []
    labels = []
    
    for _ in range(num_samples):
        r = np.random.random()
        
        # Low stress (class 0)
        if r < 0.33:
            heart_rate = np.random.normal(60, 3)
            sleep_quality = np.random.normal(8.5, 0.5)
            mood = np.random.normal(8.5, 0.5)
            anxiety = np.random.normal(2, 0.5)
            activity = np.random.normal(65, 5)
            social_support = np.random.normal(8.5, 0.5)
            workload = np.random.normal(3.5, 0.5)
            labels.append(0)
            
        # Medium stress (class 1)
        elif r < 0.66:
            heart_rate = np.random.normal(75, 3)
            sleep_quality = np.random.normal(6, 0.8)
            mood = np.random.normal(5, 1.0)
            anxiety = np.random.normal(5, 1.0)
            activity = np.random.normal(35, 8)
            social_support = np.random.normal(5, 1.0)
            workload = np.random.normal(6, 1.0)
            labels.append(1)
            
        # High stress (class 2)
        else:
            heart_rate = np.random.normal(90, 3)
            sleep_quality = np.random.normal(3.5, 1.0)
            mood = np.random.normal(2.5, 1.0)
            anxiety = np.random.normal(8, 0.5)
            activity = np.random.normal(15, 5)
            social_support = np.random.normal(3, 0.8)
            workload = np.random.normal(8.5, 0.5)
            labels.append(2)
            
        data.append([heart_rate, sleep_quality, mood, anxiety, activity, social_support, workload])
    
    return np.array(data), np.array(labels)

# Generate dataset
X, y = generate_stress_data(50000)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Build and train XGBoost model
model = XGBClassifier(
    n_estimators=300, 
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    use_label_encoder=False,
    eval_metric='mlogloss'  # avoids warning
)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Test accuracy: {accuracy * 100:.2f}%")  # ✅ percentage format

# Save model & scaler
joblib.dump(model, 'stress_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("XGBoost model training complete and saved as .pkl!")
