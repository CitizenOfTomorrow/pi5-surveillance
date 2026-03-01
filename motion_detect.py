from flask import Flask, Response, jsonify
from picamera2 import Picamera2
import cv2
import time
import os

app = Flask(__name__)

# Initialize the camera
camera = Picamera2()
camera.configure(camera.create_preview_configuration())
camera.start()

# Motion detection settings
MOTION_AREA_THRESHOLD = 5000   # min contour area to trigger motion
MOTION_DEBOUNCE_TIME = 2.0     # seconds between motion events
SAVE_DIR = "/home/oli/motion_events"
os.makedirs(SAVE_DIR, exist_ok=True)

last_motion_time = 0.0
last_motion_str = "No motion detected yet"

def generate_mjpeg():
    """Yield MJPEG frames from Picamera2 with basic motion detection."""
    global last_motion_time, last_motion_str

    prev_gray = None

    while True:
        # Capture a frame
        frame = camera.capture_array()

        # Convert Picamera2 RGB to BGR for OpenCV
        try:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        except cv2.error:
            frame_bgr = frame

        # Prepare gray blurred version
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        # Initialize previous frame
        if prev_gray is None:
            prev_gray = gray
            ret, jpeg = cv2.imencode('.jpg', frame_bgr)
            if ret:
                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n'
                )
            continue

        # Compute frame delta
        frame_delta = cv2.absdiff(prev_gray, gray)
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)

        # Detect contours (moving regions)
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        motion_detected = False

        for contour in contours:
            if cv2.contourArea(contour) < MOTION_AREA_THRESHOLD:
                continue
            motion_detected = True
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Debounced motion logging and snapshot saving
        now = time.time()
        if motion_detected and (now - last_motion_time) > MOTION_DEBOUNCE_TIME:
            last_motion_time = now
            last_motion_str = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{last_motion_str}] Motion detected!")

            # Save snapshot
            filename = os.path.join(SAVE_DIR, f"motion_{int(now)}.jpg")
            cv2.imwrite(filename, frame_bgr)
            print(f"Saved snapshot: {filename}")

        prev_gray = gray

        # Encode and yield
        ret, jpeg = cv2.imencode('.jpg', frame_bgr)
        if ret:
            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n'
            )

@app.route('/video_feed')
def video_feed():
    return Response(generate_mjpeg(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return '<img src="/video_feed" width="640" height="480">'

@app.route('/last_motion')
def last_motion():
    """Return the last motion detection timestamp as JSON."""
    return jsonify({"last_motion": last_motion_str})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True)
