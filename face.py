import cv2
from deepface import DeepFace
import numpy as np

cap = cv2.VideoCapture(0)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

prev_emotion = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        try:
            result = DeepFace.analyze(
                face,
                actions=['emotion'],
                enforce_detection=False
            )

            emotions = result[0]['emotion']
            dominant = result[0]['dominant_emotion']

            # 🔥 Smooth prediction (avoid flickering)
            if dominant != prev_emotion:
                prev_emotion = dominant

            confidence = emotions[prev_emotion]
            text = f"{prev_emotion} ({confidence:.1f}%)"

        except:
            text = "Detecting..."

        # Draw face box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # Background for text (better UI)
        cv2.rectangle(frame, (x, y-30), (x+w, y), (0, 0, 0), -1)

        # Put emotion text
        cv2.putText(frame, text, (x+5, y-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)

    cv2.imshow("Smart Emotion Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()