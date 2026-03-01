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

# --- Telegram config ---
TELEGRAM_API_KEY = os.getenv('TELEGRAM_API_KEY')
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID')

# Initialize the camera
camera = Picamera2()
# Create video configuration for recording at 1080p
video_config = camera.create_video_configuration(main={"size": (1920, 1080)})
camera.configure(video_config)

camera.start()

# Set manual focus to infinity AFTER starting the camera
# AfMode: 0 = Manual, 1 = Auto, 2 = Continuous
# LensPosition: 0.0 = infinity, 35.0 = closest focus
camera.set_controls({"AfMode": 0, "LensPosition": 0.0})

# Recording state
is_recording = False
current_recording_filename = None
encoder = None
output = None
recording_lock = threading.Lock()

def generate_mjpeg():
    while True:
        # Capture a frame as numpy array
        frame = camera.capture_array()

        # Encode to JPEG
        ret, jpeg = cv2.imencode('.jpg', frame)
        if not ret:
            continue

        # Yield in proper MJPEG format
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')

@app.route('/video_feed')
def video_feed():
    # Correct MIME type for MotionEye
    return Response(generate_mjpeg(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/motion_detected', methods=['GET', 'POST'])
def motion_detected():
    try:
        # Capture current frame
        frame = camera.capture_array()
        
        # Create motion_events directory if it doesn't exist
        os.makedirs('/home/oli/motioneye/motion_events', exist_ok=True)
        
        # Generate filename with timestamp in local timezone (Finland)
        timestamp = datetime.now(ZoneInfo('Europe/Helsinki')).strftime('%Y-%m-%dT%H:%M:%S%z')
        filename = f'/home/oli/motioneye/motion_events/motion_{timestamp}.jpg'
        
        # Save the image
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
                # Start recording
                os.makedirs('/home/oli/motioneye/videos', exist_ok=True)
                
                # Generate timestamp in local timezone (Finland)
                timestamp = datetime.now(ZoneInfo('Europe/Helsinki')).strftime('%Y-%m-%dT%H:%M:%S%z')
                # First record to h264, we'll convert after
                temp_filename = f'/home/oli/motioneye/videos/recording_{timestamp}.h264'
                current_recording_filename = f'/home/oli/motioneye/videos/recording_{timestamp}.mp4'
                
                encoder = H264Encoder(bitrate=10000000)
                output = FileOutput(temp_filename)
                camera.start_encoder(encoder, output)
                is_recording = True
                
                return jsonify({
                    'recording': True,
                    'filename': os.path.basename(current_recording_filename)
                })
            else:
                # Stop recording
                camera.stop_encoder(encoder)
                
                # Get the temp h264 file path
                temp_filename = current_recording_filename.replace('.mp4', '.h264')
                
                # Convert h264 to mp4 using ffmpeg with proper framerate
                if os.path.exists(temp_filename):
                    subprocess.run([
                        'ffmpeg', '-r', '30', '-i', temp_filename,
                        '-c:v', 'copy',
                        '-r', '30',
                        '-y',  # Overwrite output file
                        current_recording_filename
                    ], check=True, capture_output=True)
                    
                    # Remove temp h264 file
                    os.remove(temp_filename)
                
                is_recording = False
                encoder = None
                output = None
                filename = os.path.basename(current_recording_filename)
                
                return jsonify({
                    'recording': False,
                    'filename': filename
                })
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
            # Manual mode
            camera.set_controls({"AfMode": 0})
        elif mode == 1:
            # Auto (single trigger)
            camera.set_controls({"AfMode": 1, "AfTrigger": 1})
        elif mode == 2:
            # Continuous autofocus
            camera.set_controls({"AfMode": 2})
        
        return jsonify({'success': True, 'mode': mode})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/set_focus_position', methods=['POST'])
def set_focus_position():
    try:
        data = request.get_json()
        position = float(data.get('position', 0.0))
        
        print(f"Setting focus position to: {position}")
        
        # Ensure manual mode and set position
        camera.set_controls({"AfMode": 0, "LensPosition": position})
        
        # Wait a moment for the change to take effect
        time.sleep(0.2)
        
        # Verify the change
        metadata = camera.capture_metadata()
        actual_position = metadata.get('LensPosition', 0.0)
        print(f"Actual lens position: {actual_position}")
        
        return jsonify({
            'success': True, 
            'position': position,
            'actual_position': actual_position
        })
    except Exception as e:
        print(f"Error setting focus: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/get_focus_status')
def get_focus_status():
    try:
        metadata = camera.capture_metadata()
        mode = metadata.get('AfMode', 0)
        position = metadata.get('LensPosition', 0.0)
        
        return jsonify({
            'mode': mode if mode is not None else 0,
            'position': position if position is not None else 0.0
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/files')
def files_page():
    return render_template('files.html')

@app.route('/api/list_files')
def list_files():
    """List all videos and motion events with metadata"""
    try:
        videos_dir = '/home/oli/motioneye/videos'
        motion_dir = '/home/oli/motioneye/motion_events'
        
        files_data = {
            'videos': [],
            'motion_events': []
        }
        
        # Get videos
        if os.path.exists(videos_dir):
            for filename in sorted(os.listdir(videos_dir), reverse=True):
                if filename.endswith('.mp4'):
                    filepath = os.path.join(videos_dir, filename)
                    stat = os.stat(filepath)
                    files_data['videos'].append({
                        'name': filename,
                        'size': stat.st_size,
                        'modified': datetime.fromtimestamp(stat.st_mtime, ZoneInfo('Europe/Helsinki')).strftime('%Y-%m-%d %H:%M:%S'),
                        'url': f'/download/videos/{filename}'
                    })
        
        # Get motion events
        if os.path.exists(motion_dir):
            for filename in sorted(os.listdir(motion_dir), reverse=True):
                if filename.endswith('.jpg'):
                    filepath = os.path.join(motion_dir, filename)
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
    """Serve a file for download or viewing"""
    try:
        # Validate file type
        if file_type == 'videos':
            base_dir = '/home/oli/motioneye/videos'
            if not filename.endswith('.mp4'):
                abort(403)
        elif file_type == 'motion_events':
            base_dir = '/home/oli/motioneye/motion_events'
            if not filename.endswith('.jpg'):
                abort(403)
        else:
            abort(404)
        
        # Prevent directory traversal
        filepath = os.path.join(base_dir, os.path.basename(filename))
        
        if not os.path.exists(filepath):
            abort(404)
        
        return send_file(filepath, as_attachment=False)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/delete/<file_type>/<filename>', methods=['DELETE'])
def delete_file(file_type, filename):
    """Delete a file"""
    try:
        # Validate file type
        if file_type == 'videos':
            base_dir = '/home/oli/motioneye/videos'
            if not filename.endswith('.mp4'):
                abort(403)
        elif file_type == 'motion_events':
            base_dir = '/home/oli/motioneye/motion_events'
            if not filename.endswith('.jpg'):
                abort(403)
        else:
            abort(404)
        
        # Prevent directory traversal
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
    # Bind to all interfaces so MotionEye can access it
    app.run(host='0.0.0.0', port=5000, threaded=True)
