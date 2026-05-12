import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
import os

CSV_FILE = 'asl_kaggle_landmarks.csv'

if not os.path.exists(CSV_FILE):
    print(f"ERROR: {CSV_FILE} not found!")
else:
    print("Loading data...")
    df = pd.read_csv(CSV_FILE)
    X = df.iloc[:, :-1].values  
    y = df.iloc[:, -1].values   

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print('Training Optimized "Ultra-Lite" Random Forest...')
    # --- ULTRA-OPTIMIZATION ---
    # n_estimators: Reduced to 10. Fewer trees directly reduce the Java method size.
    # max_depth: Capped at 5. Shallower trees prevent deep nesting in Java.
    # min_samples_leaf: Increases to 5 to force simpler decision nodes.
    model = RandomForestClassifier(
        n_estimators=10, 
        max_depth=5, 
        min_samples_leaf=5,
        max_features='sqrt',
        random_state=42
    )
    # --------------------------
    
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"SUCCESS! Accuracy: {acc * 100:.2f}%")

    with open('asl_model_lite.p', 'wb') as f:
        pickle.dump(model, f)
    print("Model saved as asl_model_lite.p")