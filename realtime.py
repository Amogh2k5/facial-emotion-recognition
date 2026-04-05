import cv2
import torch
import time
from torchvision import transforms
from collections import deque

from models.mobilenet import MobileNetEmotion

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MobileNetEmotion().to(device)
model.load_state_dict(torch.load("mobilenet_emotion.pth", map_location=device))
model.eval()

labels = ["Angry","Disgust","Fear","Happy","Neutral","Sad","Surprise"]

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3,[0.5]*3)
])

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

buffer = deque(maxlen=10)
cap = cv2.VideoCapture(0)

prev = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray,1.3,5)

    for (x,y,w,h) in faces:
        face = frame[y:y+h, x:x+w]

        img = transform(face).unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(img)
            _, pred = torch.max(out,1)

        buffer.append(pred.item())
        emotion = labels[max(set(buffer), key=buffer.count)]

        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
        cv2.putText(frame,emotion,(x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2)

    curr = time.time()
    fps = 1/(curr-prev) if prev!=0 else 0
    prev = curr

    cv2.putText(frame,f"FPS:{int(fps)}",(10,30),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)

    cv2.imshow("Emotion Detector",frame)

    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()