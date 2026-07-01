import pickle
import os
import time
import urllib.request
import threading
import webbrowser

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import pyttsx3
from flask import Flask, Response, jsonify

# ── OpenCV colours (BGR) ──────────────────────────────────────
C_DARK   = (20, 20, 20)
C_WHITE  = (255, 255, 255)
C_ACCENT = (0, 200, 255)   # orange-yellow (#FFC800 in RGB)
C_GREEN  = (60, 200, 60)
FINGERTIPS = {4, 8, 12, 16, 20}

# ── MediaPipe & model ─────────────────────────────────────────
MODEL_PATH = 'hand_landmarker.task'
MODEL_URL  = ('https://storage.googleapis.com/mediapipe-models/'
              'hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task')

if not os.path.exists(MODEL_PATH):
    print('Downloading hand landmarker model...')
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print('Done.')

model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = mp_vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=mp_vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.3,
)
landmarker = mp_vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(0,17),(17,18),(18,19),(19,20),
]

LABELS = {0:'A',1:'B',2:'C',3:'D',4:'E',5:'F',6:'G',7:'H',8:'I',
          10:'K',11:'L',12:'M',13:'N',14:'O',15:'P',16:'Q',17:'R',
          18:'S',19:'T',20:'U',21:'V',22:'W',23:'X',24:'Y'}

# ── shared state ──────────────────────────────────────────────
shared = {
    'predicted_character': '',
    'caption_lines': [' ', ''],
    'show_captions': False,
    'last_prediction': None,
    'prediction_start_time': 0,
    'no_hand_start_time': 0,
    'max_char_per_line': 35,
}
state_lock = threading.Lock()
output_frame = None
frame_lock   = threading.Lock()

# ── drawing helpers ───────────────────────────────────────────
def draw_hand(frame, landmarks, H, W):
    pts = [(int(lm.x * W), int(lm.y * H)) for lm in landmarks]
    for s, e in HAND_CONNECTIONS:
        cv2.line(frame, pts[s], pts[e], C_GREEN, 2)
    for i, pt in enumerate(pts):
        tip = i in FINGERTIPS
        cv2.circle(frame, pt, 7 if tip else 4, C_ACCENT if tip else C_WHITE, -1)
        cv2.circle(frame, pt, 7 if tip else 4, C_DARK, 1)

def draw_corners(frame, x1, y1, x2, y2, color, t=3, ln=28):
    for px, py, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame, (px,py), (px+dx*ln, py), color, t)
        cv2.line(frame, (px,py), (px, py+dy*ln), color, t)

# ── webcam thread ─────────────────────────────────────────────
def capture_loop():
    global output_frame
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print('ERROR: No webcam found.')
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        H, W, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

        with state_lock:
            s = shared
            if results.hand_landmarks:
                s['no_hand_start_time'] = 0
                hl = results.hand_landmarks[0]
                draw_hand(frame, hl, H, W)

                xs = [lm.x for lm in hl]
                ys = [lm.y for lm in hl]
                feat = []
                for lm in hl:
                    feat.append(lm.x - min(xs))
                    feat.append(lm.y - min(ys))

                pred = LABELS[int(model.predict([np.asarray(feat)])[0])]
                s['predicted_character'] = pred

                if pred == s['last_prediction']:
                    if time.time() - s['prediction_start_time'] >= 1:
                        cl = s['caption_lines']
                        if len(cl[1]) >= s['max_char_per_line']:
                            cl[0] = cl[1]
                            cl[1] = ''
                        cl[1] += pred
                        s['prediction_start_time'] = time.time()
                else:
                    s['last_prediction'] = pred
                    s['prediction_start_time'] = time.time()

                x1 = int(min(xs)*W)-25; y1 = int(min(ys)*H)-25
                x2 = int(max(xs)*W)+25; y2 = int(max(ys)*H)+25
                draw_corners(frame, x1, y1, x2, y2, C_ACCENT)
            else:
                s['predicted_character'] = ''
                nhs = s['no_hand_start_time']
                if nhs == 0:
                    s['no_hand_start_time'] = time.time()
                elif time.time() - nhs >= 1:
                    cl = s['caption_lines']
                    if cl[1] and not cl[1].endswith(' '):
                        cl[1] += ' '
                    s['no_hand_start_time'] = time.time()

        with frame_lock:
            output_frame = frame.copy()

    cap.release()

# ── TTS ───────────────────────────────────────────────────────
def tts_text(text):
    engine = pyttsx3.init()
    engine.setProperty('rate', 120)
    engine.setProperty('volume', 1)
    voices = engine.getProperty('voices')
    engine.setProperty('voice', voices[1].id)
    engine.say(text)
    engine.runAndWait()
    del engine

# ── Flask ─────────────────────────────────────────────────────
app = Flask(__name__)

HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ASL Hand Sign Detector</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: #0a0a0f;
    color: #e8e8e8;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }

  header {
    padding: 18px 32px;
    display: flex;
    align-items: center;
    gap: 14px;
    background: rgba(255,255,255,0.03);
    border-bottom: 1px solid rgba(255,200,0,0.2);
    backdrop-filter: blur(10px);
  }
  .logo-icon {
    width: 38px; height: 38px;
    background: linear-gradient(135deg, #ffc800, #ff8800);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.3rem;
    box-shadow: 0 4px 15px rgba(255,200,0,0.3);
  }
  header h1 { font-size: 1.2rem; font-weight: 600; letter-spacing: 0.3px; }
  header h1 span { color: #ffc800; }
  .header-right {
    margin-left: auto;
    display: flex; align-items: center; gap: 10px;
  }
  .status-pill {
    display: flex; align-items: center; gap: 7px;
    padding: 5px 12px;
    border-radius: 20px;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    font-size: 0.78rem;
    color: #888;
  }
  .dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: #333; transition: all 0.3s;
  }
  .dot.live { background: #4caf50; box-shadow: 0 0 8px #4caf50; }

  .main {
    flex: 1;
    display: flex;
    gap: 20px;
    padding: 24px 28px;
    max-width: 1280px;
    margin: 0 auto;
    width: 100%;
  }

  /* ── video panel ── */
  .video-panel {
    flex: 1;
    border-radius: 18px;
    overflow: hidden;
    background: #111118;
    border: 1px solid rgba(255,200,0,0.15);
    box-shadow: 0 0 60px rgba(255,200,0,0.06), 0 20px 60px rgba(0,0,0,0.5);
    position: relative;
    min-height: 360px;
    display: flex; align-items: center; justify-content: center;
  }
  .video-panel img { width: 100%; display: block; border-radius: 17px; }
  .video-label {
    position: absolute; top: 14px; left: 14px;
    background: rgba(0,0,0,0.6);
    border: 1px solid rgba(255,200,0,0.3);
    color: #ffc800;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    padding: 4px 10px;
    border-radius: 6px;
    text-transform: uppercase;
  }

  /* ── sidebar ── */
  .sidebar {
    width: 270px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }

  .card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 18px 20px;
    transition: border-color 0.3s;
  }
  .card.highlight { border-color: rgba(255,200,0,0.3); }
  .card-label {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 1.8px;
    color: #555;
    margin-bottom: 10px;
    font-weight: 600;
  }

  /* prediction letter */
  .letter-wrap {
    display: flex;
    align-items: center;
    justify-content: center;
    height: 110px;
    position: relative;
  }
  .letter-bg {
    position: absolute;
    width: 100px; height: 100px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(255,200,0,0.08) 0%, transparent 70%);
    transition: opacity 0.3s;
  }
  #letter {
    font-size: 5.5rem;
    font-weight: 800;
    color: #ffc800;
    text-shadow: 0 0 30px rgba(255,200,0,0.5);
    line-height: 1;
    transition: transform 0.1s ease;
    position: relative;
    z-index: 1;
  }
  #letter.pop { animation: pop 0.18s ease; }
  @keyframes pop {
    0%   { transform: scale(1.4); opacity: 0.5; }
    100% { transform: scale(1);   opacity: 1;   }
  }

  /* caption */
  .caption-body { min-height: 58px; }
  .cap-line { font-size: 0.88rem; line-height: 1.7; word-break: break-all; }
  .cap-line.dim { color: #555; }
  .cap-line.active { color: #ddd; }
  .cap-placeholder { color: #333; font-style: italic; font-size: 0.82rem; }

  /* buttons */
  .btn {
    width: 100%;
    padding: 13px 16px;
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.09);
    background: rgba(255,255,255,0.04);
    color: #ccc;
    font-size: 0.88rem;
    font-family: inherit;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.2s ease;
    display: flex; align-items: center; justify-content: center; gap: 8px;
  }
  .btn:hover { background: rgba(255,255,255,0.09); color: #fff; transform: translateY(-1px); }
  .btn:active { transform: translateY(0); }
  .btn.on {
    background: rgba(255,200,0,0.12);
    border-color: rgba(255,200,0,0.4);
    color: #ffc800;
  }
  .btn.speak:hover {
    background: rgba(100,180,255,0.12);
    border-color: rgba(100,180,255,0.4);
    color: #64b4ff;
  }

  /* clear button */
  .btn.clear { font-size: 0.8rem; padding: 9px; color: #555; }
  .btn.clear:hover { color: #ff6b6b; border-color: rgba(255,107,107,0.4); background: rgba(255,107,107,0.08); }
</style>
</head>
<body>

<header>
  <div class="logo-icon">🖐</div>
  <h1>ASL Hand Sign <span>Detector</span></h1>
  <div class="header-right">
    <div class="status-pill">
      <div class="dot" id="dot"></div>
      <span id="status-text">No hand</span>
    </div>
  </div>
</header>

<div class="main">
  <div class="video-panel">
    <div class="video-label">Live</div>
    <img src="/video_feed" alt="Camera feed">
  </div>

  <div class="sidebar">

    <div class="card" id="pred-card">
      <div class="card-label">Detected Sign</div>
      <div class="letter-wrap">
        <div class="letter-bg"></div>
        <div id="letter">—</div>
      </div>
    </div>

    <div class="card">
      <div class="card-label">Caption</div>
      <div class="caption-body">
        <div class="cap-line dim" id="line0"></div>
        <div class="cap-line active" id="line1">
          <span class="cap-placeholder">Start signing...</span>
        </div>
      </div>
    </div>

    <button class="btn" id="captionBtn" onclick="toggleCaptions()">
      <span>💬</span><span>Captions: OFF</span>
    </button>
    <button class="btn speak" onclick="speak()">
      <span>🔊</span><span>Speak Caption</span>
    </button>
    <button class="btn clear" onclick="clearCaption()">
      ✕ Clear caption
    </button>

  </div>
</div>

<script>
  let prevLetter = '';

  function updateState() {
    fetch('/state').then(r => r.json()).then(d => {
      const letterEl = document.getElementById('letter');
      const dot      = document.getElementById('dot');
      const statusTx = document.getElementById('status-text');
      const line0    = document.getElementById('line0');
      const line1    = document.getElementById('line1');
      const predCard = document.getElementById('pred-card');
      const btn      = document.getElementById('captionBtn');

      const ltr = d.predicted_character || '—';
      if (ltr !== prevLetter) {
        letterEl.textContent = ltr;
        letterEl.classList.remove('pop');
        void letterEl.offsetWidth;
        letterEl.classList.add('pop');
        prevLetter = ltr;
      }

      const live = !!d.predicted_character;
      dot.className       = 'dot' + (live ? ' live' : '');
      statusTx.textContent = live ? 'Hand detected' : 'No hand';
      predCard.className  = 'card' + (live ? ' highlight' : '');

      line0.textContent = d.caption_lines[0].trim();
      const t = d.caption_lines[1].trim();
      line1.innerHTML = t ? t : '<span class="cap-placeholder">Start signing...</span>';

      const on = d.show_captions;
      btn.className = 'btn' + (on ? ' on' : '');
      btn.innerHTML = '<span>💬</span><span>Captions: ' + (on ? 'ON' : 'OFF') + '</span>';
    });
  }

  function toggleCaptions() { fetch('/toggle_captions', { method: 'POST' }).then(updateState); }
  function speak()           { fetch('/speak', { method: 'POST' }); }
  function clearCaption()    { fetch('/clear_caption', { method: 'POST' }).then(updateState); }

  setInterval(updateState, 150);
  updateState();
</script>
</body>
</html>'''


def generate_frames():
    global output_frame
    while True:
        frame_copy = None
        with frame_lock:
            if output_frame is not None:
                frame_copy = output_frame.copy()
        if frame_copy is not None:
            _, jpeg = cv2.imencode('.jpg', frame_copy, [cv2.IMWRITE_JPEG_QUALITY, 85])
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                   + jpeg.tobytes() + b'\r\n')
        else:
            time.sleep(0.01)


@app.route('/')
def index():
    return HTML

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/state')
def get_state():
    with state_lock:
        return jsonify({
            'predicted_character': shared['predicted_character'],
            'caption_lines':       list(shared['caption_lines']),
            'show_captions':       shared['show_captions'],
        })

@app.route('/toggle_captions', methods=['POST'])
def toggle_captions():
    with state_lock:
        shared['show_captions'] = not shared['show_captions']
    return '', 204

@app.route('/speak', methods=['POST'])
def speak():
    with state_lock:
        text = f"{shared['caption_lines'][0]} {shared['caption_lines'][1]}".strip()
    if text:
        threading.Thread(target=tts_text, args=(text,), daemon=True).start()
    return '', 204

@app.route('/clear_caption', methods=['POST'])
def clear_caption():
    with state_lock:
        shared['caption_lines'] = [' ', '']
    return '', 204


if __name__ == '__main__':
    threading.Thread(target=capture_loop, daemon=True).start()
    print('\n  Open in browser: http://localhost:5000\n')
    webbrowser.open('http://localhost:5000')
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
