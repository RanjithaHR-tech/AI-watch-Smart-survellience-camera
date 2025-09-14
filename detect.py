from flask import Flask, render_template, Response
import cv2
import threading
import time
import winsound
from ultralytics import YOLO

app = Flask(__name__)

model = YOLO('best.pt')
alarm_classes = [15, 9, 7]  # monkey, fox, elephant
alarm_active = False
camera = cv2.VideoCapture(0)

def play_alarm():
    global alarm_active
    winsound.PlaySound("sound.wav", winsound.SND_FILENAME)
    time.sleep(2)
    alarm_active = False

def generate_frames():
    global alarm_active
    while True:
        success, frame = camera.read()
        if not success:
            break

        results = model(frame, conf=0.6, verbose=False)[0]
        annotated_frame = results.plot()

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf_score = float(box.conf[0])
            if cls_id in alarm_classes and conf_score > 0.6:
                if not alarm_active:
                    alarm_active = True
                    threading.Thread(target=play_alarm).start()
                break

        _, buffer = cv2.imencode('.jpg', annotated_frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)
