import cv2
import os

person_name = input("Enter the name of the person: ").strip()
dataset_path = 'dataset'  

person_folder = os.path.join(dataset_path, person_name)
os.makedirs(person_folder, exist_ok=True)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)
count = 0

total_images = 1

print("[INFO] Starting to collect images. Look at the camera...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (800, 800))  
        file_path = os.path.join(person_folder, f'{count}.jpg')
        cv2.imwrite(file_path, face)
        count += 1

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f'Image: {count}/{total_images}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow('Face Capture', frame)

    if cv2.waitKey(1) == 27 or count >= total_images: 
        break

cap.release()
cv2.destroyAllWindows()

print(f"[INFO] Collected {count} face images for '{person_name}'")
