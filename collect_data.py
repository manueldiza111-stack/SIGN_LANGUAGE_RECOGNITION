import cv2
import mediapipe as mp
import pickle
import os

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
data = []
labels = []

# For FSL Research, specify which letter you are currently recording
current_label = input("Enter the character/letter you are recording (e.g., A): ")

print(f"Recording for letter: {current_label}")
print("How to use: Press 'S' to save the current hand shape. Press 'Q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Check for 'S' key press
            if cv2.waitKey(1) & 0xFF == ord('s'):
                landmarks = []
                # Only X and Y are usually used for 2D sign detection
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y]) 
                
                data.append(landmarks)
                labels.append(current_label)
                print(f"Captured {current_label}! Total samples: {len(data)}")

    cv2.imshow("FSL Data Collection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Save to Pickle to match your train_model.py expectations
if data:
    with open('data.pickle', 'wb') as f:
        pickle.dump({'data': data, 'labels': labels}, f)
    print("\nSUCCESS: Data saved to data.pickle!")
else:
    print("\nNo data was captured.")

cap.release()
cv2.destroyAllWindows()