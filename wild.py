from flask import Flask, render_template, Response
import threading
import time
from ultralytics import YOLO
from twilio.rest import Client
import hardware_control  # buzzer control module

# PiCamera imports
from picamera.array import PiRGBArray
from picamera import PiCamera
import cv2

app = Flask(_name_)

# Twilio credentials (replace with your actual credentials)
account_sid = 'AC94b5693233a600e91194ab2831c88caf9'
auth_token = '6488919c35c140d8ec87dc7b79231db'
twilio_from = '‪+18574284540‬'
farm_owner_to = '‪+919495175828‬'
client = Client(account_sid, auth_token)

# Load YOLO model
model = YOLO('best.pt')
alarm_classes = [15, 9, 7]  # example class IDs (monkey, fox, elephant)
alarm_active = False

# Initialize PiCamera
camera = PiCamera()
camera.resolution = (640, 480)
camera.framerate = 16
raw_capture = PiRGBArray(camera, size=(640, 480))
time.sleep(2)  # Camera warm-up time

def alert_owner():
    global alarm_active
    try:
        # Send SMS alert
        message = client.messages.create(
            body='🚨 Wild animal detected on the farm!',
            from_=twilio_from,
            to=farm_owner_to
        )
        print(f"📩 SMS sent: {message.sid}")

        # Activate buzzer
        hardware_control.activate_buzzer()

        time.sleep(5)  # avoid alert flooding
    except Exception as e:
        print(f"Error sending alert or buzzer: {e}")
    finally:
        alarm_active = False

def generate_frames():
    global alarm_active
    for frame in camera.capture_continuous(raw_capture, format="bgr", use_video_port=True):
        image = frame.array
        results = model(image, conf=0.6, verbose=False)[0]
        annotated_frame = results.plot()

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf_score = float(box.conf[0])
            if cls_id in alarm_classes and conf_score > 0.6:
                if not alarm_active:
                    alarm_active = True
                    threading.Thread(target=alert_owner).start()
 break

        ret, jpeg = cv2.imencode('.jpg', annotated_frame)
        if not ret:
            raw_capture.truncate(0)
            continue

        frame_bytes = jpeg.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        raw_capture.truncate(0)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if _name_ == '_main_':
    app.run(host='0.0.0.0', port=5000, debug=True)