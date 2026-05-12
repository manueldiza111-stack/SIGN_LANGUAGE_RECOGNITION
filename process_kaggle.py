import cv2
import mediapipe as mp
import pandas as pd
import os

# 1. Setup MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True, 
    max_num_hands=1, 
    min_detection_confidence=0.5
)

# 2. Configuration
DATA_DIR = './Datasets'
data = []
labels = []

if not os.path.exists(DATA_DIR):
    print(f"ERROR: The folder '{DATA_DIR}' was not found.")
else:
    print(f"Scanning folder: {DATA_DIR}...")
    
    for label in os.listdir(DATA_DIR):
        label_path = os.path.join(DATA_DIR, label)
        if not os.path.isdir(label_path):
            continue
            
        print(f"Processing Letter: {label}...", end="\r")
        
        for img_name in os.listdir(label_path):
            img_path = os.path.join(label_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue 
                
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    landmarks = []
                    # OPTIMIZATION: Only capture X and Y
                    # This reduces features from 63 to 42 for a lighter model
                    for lm in hand_landmarks.landmark:
                        landmarks.extend([lm.x, lm.y])
                    
                    data.append(landmarks)
                    labels.append(label)

    # 4. Save results to CSV
    if len(data) > 0:
        df = pd.DataFrame(data)
        df['target'] = labels 
        csv_name = "asl_kaggle_landmarks.csv"
        df.to_csv(csv_name, index=False)
        print(f"\nSUCCESS! Total Images Processed: {len(data)}")
    else:
        print("\nFAILED: No hand landmarks detected.")

hands.close()