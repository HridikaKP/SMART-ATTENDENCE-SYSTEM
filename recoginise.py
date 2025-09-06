import cv2
import os
from deepface import DeepFace
import numpy as np


# Path to dataset
dataset_path = "dataset"

# Load all registered images and labels
registered_faces = []
labels = []

for person_name in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path, person_name)
    if not os.path.isdir(person_folder):
        continue
    
    for img_file in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_file)
        registered_faces.append(img_path)
        labels.append(person_name)

print(f"[INFO] Loaded {len(registered_faces)} registered face images.")

# Initialize webcam
cap = cv2.VideoCapture(0)
print("[INFO] Starting webcam for recognition...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Save the current frame temporarily
    cv2.imwrite("temp.jpg", frame)

    recognized = False
    recognized_name = "Unknown"

    # Compare with registered images
    for idx, reg_img in enumerate(registered_faces):
        try:
            result = DeepFace.verify(img1_path=reg_img, img2_path="temp.jpg", model_name="VGG-Face", enforce_detection=False)
            if result["verified"]:
                recognized = True
                recognized_name = labels[idx]
                break
        except Exception as e:
            print(f"[ERROR] {e}")

    # Display result
    cv2.putText(frame, f"Detected: {recognized_name}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if recognized else (0, 0, 255), 2)
    cv2.imshow("Face Recognition", frame)

    # Exit on ESC key
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
