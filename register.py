import cv2
import os

# Enter name
name = input("Enter person name: ")

# Create folder
dataset_path = "dataset"
person_path = os.path.join(dataset_path, name)

os.makedirs(person_path, exist_ok=True)

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

count = 0

print("📸 Capturing faces... Look at camera")

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1

        face_img = gray[y:y+h, x:x+w]

        file_path = os.path.join(person_path, f"{count}.jpg")
        cv2.imwrite(file_path, face_img)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, f"Capturing {count}/20", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Register Face", frame)

    # Stop after 20 images
    if count >= 20:
        break

    # Press ESC to stop early
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()

print(f"✅ {name} registered successfully!")