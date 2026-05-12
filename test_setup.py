import cv2
import mediapipe as mp

print("--- System Check ---")
print("OpenCV version:", cv2.__version__)
print("MediaPipe is loaded successfully!")

# This part tests if your webcam is working
cap = cv2.VideoCapture(0)
ret, frame = cap.read()

if ret:
    print("Camera check: SUCCESS! I can see you.")
    # Show the camera feed for 3 seconds so you can see it works
    cv2.imshow("Setup Test", frame)
    cv2.waitKey(3000) 
else:
    print("Camera check: FAILED. Check if another app (like Zoom or Teams) is using your camera.")

cap.release()
cv2.destroyAllWindows()