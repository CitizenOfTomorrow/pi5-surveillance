from flask import Flask, Response, jsonify, render_template, request, send_file, abort
from picamera2 import Picamera2
from picamera2.encoders import H264Encoder
from picamera2.outputs import FileOutput
import cv2
import time
import os
import threading
from datetime import datetime
from zoneinfo import ZoneInfo
import subprocess
from dotenv import load_dotenv
import sendtelegram

load_dotenv()

app = Flask(__name__)

# --- Paths ---
BASE_DIR          = os.path.dirname(os.path.abspath(__file__))
MOTION_EVENTS_DIR = os.path.join(BASE_DIR, 'motion_events')
VIDEOS_DIR        = os.path.join(BASE_DIR, 'videos')

# Create storage directories on startup if they don't exist
os.makedirs(MOTION_EVENTS_DIR, exist_ok=True)
os.makedirs(VIDEOS_DIR, exist_ok=True)

# --- Telegram config ---
TELEGRAM_API_KEY = os.getenv('TELEGRAM_API_KEY')
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID')

# --- Motion detection config ---
MOTION_AREA_THRESHOLD   = int(os.getenv('MOTION_AREA_THRESHOLD', 5000))   # min changed-pixel count
MOTION_NOISE_LEVEL      = int(os.getenv('MOTION_NOISE_LEVEL', 32))        # per-pixel change must exceed this (0-255)
MOTION_EMA_ALPHA        = float(os.getenv('MOTION_EMA_ALPHA', 0.5))       # exponential moving average weight for new frame
MOTION_DEBOUNCE_TIME    = float(os.getenv('MOTION_DEBOUNCE_TIME', 10.0))  # seconds between alerts

# Initialize the camera but do NOT start it — camera.start() is what burns CPU
camera = Picamera2()
video_config = camera.create_video_configuration(main={"size": (1920, 1080)})
camera.configure(video_config)
# camera starts stopped; toggle_surveillance will call camera.start()/stop()

# Recording state
is_recording = False
current_recording_filename = None
encoder = None
output = None
recording_lock = threading.Lock()

# Motion detection state
motion_detection_enabled = False
motion_detection_lock = threading.Lock()
last_motion_time = 0.0
last_motion_str = 'No motion detected yet'

# Master surveillance switch — controls both capture and motion detection
surveillance_active = False
surveillance_lock = threading.Lock()
surveillance_event = threading.Event()  # signals capture thread to wake immediately

# Shared latest frame for motion detection thread
latest_frame = None
latest_frame_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Continuous capture thread — sleeps with no camera activity when idle
# ---------------------------------------------------------------------------

def capture_loop():
    global latest_frame
    while True:
        # Block here until surveillance is activated
        surveillance_event.wait()

        with surveillance_lock:
            active = surveillance_active

        if not active:
            # Spurious wake or just turned off — clear and go back to waiting
            surveillance_event.clear()
            with latest_frame_lock:
                latest_frame = None
            continue

        frame = camera.capture_array()
        with latest_frame_lock:
            latest_frame = frame
        time.sleep(0.033)  # ~30 fps

_capture_thread = threading.Thread(target=capture_loop, daemon=True)
_capture_thread.start()


# ---------------------------------------------------------------------------
# Motion detection background thread
# ---------------------------------------------------------------------------

def motion_detection_loop():
    global last_motion_time, last_motion_str

    ref_frame = None  # float32 exponential moving average reference

    while True:
        with motion_detection_lock:
            enabled = motion_detection_enabled

        if not enabled:
            ref_frame = None  # reset on re-enable so no false trigger on resume
            time.sleep(0.5)
            continue

        with latest_frame_lock:
            frame = latest_frame.copy() if latest_frame is not None else None

        if frame is None:
            time.sleep(0.1)
            continue

        try:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        except cv2.error:
            frame_bgr = frame

        # Step 1 — grayscale only, no blur (noise gate handles per-pixel noise)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray_f = gray.astype('float32')

        # Step 2 — seed the reference frame on first run
        if ref_frame is None:
            ref_frame = gray_f.copy()
            time.sleep(0.1)
            continue

        # Step 3 — per-pixel absolute diff against the reference frame
        diff = cv2.absdiff(gray_f, ref_frame).astype('uint8')

        # Step 4 — noise gate: zero out pixels that haven't changed enough
        _, noise_mask = cv2.threshold(diff, MOTION_NOISE_LEVEL, 255, cv2.THRESH_BINARY)

        # Step 5 — despeckle: erode first (removes isolated noise dots),
        #           then dilate (merges nearby real motion regions)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        despeckled = cv2.erode(noise_mask, kernel, iterations=1)
        despeckled = cv2.dilate(despeckled, kernel, iterations=2)

        # Step 6 — count changed pixels and compare against area threshold
        changed_pixels = cv2.countNonZero(despeckled)
        motion_detected = changed_pixels >= MOTION_AREA_THRESHOLD

        # Step 7 — on trigger: save snapshot + send Telegram alert
        now = time.time()
        if motion_detected and (now - last_motion_time) > MOTION_DEBOUNCE_TIME:
            last_motion_time = now
            last_motion_str = datetime.now(ZoneInfo('Europe/Helsinki')).strftime('%Y-%m-%d %H:%M:%S')

            timestamp = datetime.now(ZoneInfo('Europe/Helsinki')).strftime('%Y-%m-%dT%H:%M:%S%z')
            snapshot_path = os.path.join(MOTION_EVENTS_DIR, f'motion_{timestamp}.jpg')
            cv2.imwrite(snapshot_path, frame_bgr)

            try:
                sendtelegram.send_photo(
                    TELEGRAM_API_KEY, TELEGRAM_CHAT_ID,
                    snapshot_path,
                    caption=f'🚨 Motion detected at {last_motion_str}'
                )
            except Exception as e:
                app.logger.error(f'Telegram alert failed: {e}')
            print(f'Motion detected at {last_motion_str} with {changed_pixels} changed pixels')

        # Step 8 — update reference frame with exponential moving average
        # ref = alpha * current + (1 - alpha) * ref
        # With alpha=0.5 this gives: ½·N + ¼·N-1 + ⅛·N-2 … matching Motion's formula
        ref_frame = MOTION_EMA_ALPHA * gray_f + (1.0 - MOTION_EMA_ALPHA) * ref_frame

        time.sleep(0.1)


# Start motion detection thread as daemon
_motion_thread = threading.Thread(target=motion_detection_loop, daemon=True)
_motion_thread.start()


# ---------------------------------------------------------------------------
# MJPEG stream — reads from the shared frame, never calls camera directly
# ---------------------------------------------------------------------------

def generate_mjpeg():
    while True:
        with latest_frame_lock:
            frame = latest_frame.copy() if latest_frame is not None else None

        if frame is None:
            time.sleep(0.033)
            continue

        ret, jpeg = cv2.imencode('.jpg', frame)
        if not ret:
            continue

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route('/video_feed')
def video_feed():
    return Response(generate_mjpeg(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/surveillance_status')
def surveillance_status():
    return jsonify({
        'active': surveillance_active,
        'motion_enabled': motion_detection_enabled,
        'last_motion': last_motion_str,
        'recording': is_recording,
    })

@app.route('/toggle_surveillance', methods=['POST'])
def toggle_surveillance():
    global surveillance_active, motion_detection_enabled
    with surveillance_lock:
        surveillance_active = not surveillance_active
        turning_on = surveillance_active

    if turning_on:
        camera.start()
        camera.set_controls({"AfMode": 0, "LensPosition": 0.0})
        surveillance_event.set()
    else:
        with motion_detection_lock:
            motion_detection_enabled = False
        surveillance_event.clear()
        with latest_frame_lock:
            latest_frame = None
        camera.stop()

    return jsonify({
        'active': surveillance_active,
        'motion_enabled': motion_detection_enabled,
        'last_motion': last_motion_str,
        'recording': is_recording,
    })

@app.route('/motion_detection_status')
def motion_detection_status():
    return jsonify({
        'enabled': motion_detection_enabled,
        'last_motion': last_motion_str,
    })

@app.route('/toggle_motion_detection', methods=['POST'])
def toggle_motion_detection():
    global motion_detection_enabled
    with motion_detection_lock:
        motion_detection_enabled = not motion_detection_enabled
    return jsonify({
        'enabled': motion_detection_enabled,
        'last_motion': last_motion_str,
    })

@app.route('/motion_detected', methods=['GET', 'POST'])
def motion_detected():
    try:
        frame = camera.capture_array()
        os.makedirs(MOTION_EVENTS_DIR, exist_ok=True)
        timestamp = datetime.now(ZoneInfo('Europe/Helsinki')).strftime('%Y-%m-%dT%H:%M:%S%z')
        filename = os.path.join(MOTION_EVENTS_DIR, f'motion_{timestamp}.jpg')
        cv2.imwrite(filename, frame)
        return {'status': 'success', 'filename': filename}, 200
    except Exception as e:
        return {'status': 'error', 'message': str(e)}, 500

@app.route('/record')
def record_page():
    return render_template('record.html')

@app.route('/toggle_recording', methods=['POST'])
def toggle_recording():
    global is_recording, current_recording_filename, encoder, output

    with recording_lock:
        try:
            if not is_recording:
                os.makedirs(VIDEOS_DIR, exist_ok=True)
                timestamp = datetime.now(ZoneInfo('Europe/Helsinki')).strftime('%Y-%m-%dT%H:%M:%S%z')
                temp_filename = os.path.join(VIDEOS_DIR, f'recording_{timestamp}.h264')
                current_recording_filename = os.path.join(VIDEOS_DIR, f'recording_{timestamp}.mp4')
                encoder = H264Encoder(bitrate=10000000)
                output = FileOutput(temp_filename)
                camera.start_encoder(encoder, output)
                is_recording = True
                return jsonify({'recording': True, 'filename': os.path.basename(current_recording_filename)})
            else:
                camera.stop_encoder(encoder)
                temp_filename = current_recording_filename.replace('.mp4', '.h264')
                if os.path.exists(temp_filename):
                    subprocess.run([
                        'ffmpeg', '-r', '30', '-i', temp_filename,
                        '-c:v', 'copy', '-r', '30', '-y',
                        current_recording_filename
                    ], check=True, capture_output=True)
                    os.remove(temp_filename)
                is_recording = False
                encoder = None
                output = None
                filename = os.path.basename(current_recording_filename)
                return jsonify({'recording': False, 'filename': filename})
        except Exception as e:
            is_recording = False
            return jsonify({'error': str(e)}), 500

@app.route('/recording_status')
def recording_status():
    return jsonify({
        'recording': is_recording,
        'filename': os.path.basename(current_recording_filename) if current_recording_filename else None
    })

@app.route('/focus')
def focus_page():
    return render_template('focus.html')

@app.route('/set_focus_mode', methods=['POST'])
def set_focus_mode():
    try:
        data = request.get_json()
        mode = data.get('mode', 0)
        if mode == 0:
            camera.set_controls({"AfMode": 0})
        elif mode == 1:
            camera.set_controls({"AfMode": 1, "AfTrigger": 1})
        elif mode == 2:
            camera.set_controls({"AfMode": 2})
        return jsonify({'success': True, 'mode': mode})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/set_focus_position', methods=['POST'])
def set_focus_position():
    try:
        data = request.get_json()
        position = float(data.get('position', 0.0))
        camera.set_controls({"AfMode": 0, "LensPosition": position})
        time.sleep(0.2)
        metadata = camera.capture_metadata()
        actual_position = metadata.get('LensPosition', 0.0)
        return jsonify({'success': True, 'position': position, 'actual_position': actual_position})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/get_focus_status')
def get_focus_status():
    try:
        metadata = camera.capture_metadata()
        return jsonify({
            'mode': metadata.get('AfMode', 0) or 0,
            'position': metadata.get('LensPosition', 0.0) or 0.0,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/files')
def files_page():
    return render_template('files.html')

@app.route('/api/list_files')
def list_files():
    try:
        files_data = {'videos': [], 'motion_events': []}

        if os.path.exists(VIDEOS_DIR):
            for filename in sorted(os.listdir(VIDEOS_DIR), reverse=True):
                if filename.endswith('.mp4'):
                    filepath = os.path.join(VIDEOS_DIR, filename)
                    stat = os.stat(filepath)
                    files_data['videos'].append({
                        'name': filename,
                        'size': stat.st_size,
                        'modified': datetime.fromtimestamp(stat.st_mtime, ZoneInfo('Europe/Helsinki')).strftime('%Y-%m-%d %H:%M:%S'),
                        'url': f'/download/videos/{filename}'
                    })

        if os.path.exists(MOTION_EVENTS_DIR):
            for filename in sorted(os.listdir(MOTION_EVENTS_DIR), reverse=True):
                if filename.endswith('.jpg'):
                    filepath = os.path.join(MOTION_EVENTS_DIR, filename)
                    stat = os.stat(filepath)
                    files_data['motion_events'].append({
                        'name': filename,
                        'size': stat.st_size,
                        'modified': datetime.fromtimestamp(stat.st_mtime, ZoneInfo('Europe/Helsinki')).strftime('%Y-%m-%d %H:%M:%S'),
                        'url': f'/download/motion_events/{filename}'
                    })

        return jsonify(files_data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download/<file_type>/<filename>')
def download_file(file_type, filename):
    try:
        if file_type == 'videos':
            base_dir = VIDEOS_DIR
            if not filename.endswith('.mp4'):
                abort(403)
        elif file_type == 'motion_events':
            base_dir = MOTION_EVENTS_DIR
            if not filename.endswith('.jpg'):
                abort(403)
        else:
            abort(404)
        filepath = os.path.join(base_dir, os.path.basename(filename))
        if not os.path.exists(filepath):
            abort(404)
        return send_file(filepath, as_attachment=False)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/delete/<file_type>/<filename>', methods=['DELETE'])
def delete_file(file_type, filename):
    try:
        if file_type == 'videos':
            base_dir = VIDEOS_DIR
            if not filename.endswith('.mp4'):
                abort(403)
        elif file_type == 'motion_events':
            base_dir = MOTION_EVENTS_DIR
            if not filename.endswith('.jpg'):
                abort(403)
        else:
            abort(404)
        filepath = os.path.join(base_dir, os.path.basename(filename))
        if not os.path.exists(filepath):
            abort(404)
        os.remove(filepath)
        return jsonify({'success': True, 'message': f'Deleted {filename}'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/send_telegram', methods=['POST'])
def send_telegram():
    try:
        data = request.get_json() or {}
        message = data.get('message', '').strip()
        include_snapshot = data.get('snapshot', False)
        if not message:
            return jsonify({'error': 'No message provided'}), 400
        if include_snapshot:
            frame = camera.capture_array()
            snapshot_path = '/tmp/telegram_snapshot.jpg'
            cv2.imwrite(snapshot_path, frame)
            sendtelegram.send_photo(TELEGRAM_API_KEY, TELEGRAM_CHAT_ID, snapshot_path, caption=message)
        else:
            sendtelegram.send_message(TELEGRAM_API_KEY, TELEGRAM_CHAT_ID, message)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True)
