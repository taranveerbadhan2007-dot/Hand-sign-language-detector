# Sign Language Detection — Detailed File Reference

## Project Overview

This project is a real-time American Sign Language (ASL) hand sign classifier. It uses a webcam feed, MediaPipe's hand landmark detection, and a Random Forest machine learning model to recognize static ASL letters (A–Y, excluding J and Z which require motion). The interface runs in the browser via a Flask web server. The project is structured as a four-stage pipeline: image collection → feature extraction → model training → live inference.

---

## Pipeline at a Glance

```
collect_imgs.py  →  create_dataset.py  →  train_classifier.py  →  Hand_Sign_Classifier.py
   (capture)           (extract features)       (train model)         (browser web app)
       ↓                      ↓                      ↓
   ./data/              data.pickle               model.p
```

---

## Setting Up & Running the Project

### Requirements

- **Python 3.11** — mediapipe 0.10.x only supports Python 3.8–3.12. Python 3.13 will fail.
- A working webcam.

### Step 1 — Check Python 3.11 is available

```powershell
py -3.11 --version
```

If not installed, download it from [python.org](https://www.python.org/downloads/) and check **"Add to PATH"** during install.

### Step 2 — Create a virtual environment with Python 3.11

Always use a virtual environment to isolate dependencies from your global Python installation.

```powershell
# Create the venv using Python 3.11 specifically
py -3.11 -m venv venv

# Activate it (Windows PowerShell)
venv\Scripts\activate
```

Your terminal prompt will show `(venv)` when the environment is active.

### Step 3 — Install dependencies

```powershell
pip install -r requirements.txt
```

> **Note:** On first run, `Hand_Sign_Classifier.py` will automatically download `hand_landmarker.task` (~8 MB) from Google's servers. This only happens once.

### Step 4 — Run the app

**Option A — Use the pre-trained model (recommended, no setup needed):**

```powershell
python Hand_Sign_Classifier.py
```

The browser will open automatically at `http://localhost:5000`.

**Option B — Retrain from scratch (only needed if you collect new data):**

```powershell
# 1. Collect images (set start_class/end_class in collect_imgs.py first)
python collect_imgs.py

# 2. Extract hand landmarks from images
python create_dataset.py

# 3. Train the model
python train_classifier.py

# 4. Launch the app
python Hand_Sign_Classifier.py
```

### Using the app

| Action | How |
|---|---|
| Sign a letter | Hold your hand in front of the webcam |
| Commit a letter to caption | Hold the same sign for **1 second** |
| Insert a space | Lower your hand for **1 second** |
| Toggle captions panel | Click **Captions** button |
| Read caption aloud | Click **Speak Caption** button |
| Clear caption | Click **✕ Clear caption** |

---

## Files

### 1. `collect_imgs.py` — Image Collection

**Purpose:** Captures raw training images from the webcam and saves them to disk, organized by class (sign label).

**How it works:**

- Creates a `./data/` directory if it doesn't exist.
- Iterates over a range of class IDs (`start_class` to `end_class`, currently both set to `23`), creating a subdirectory for each class (e.g., `./data/23/`).
- For each class, opens a live webcam window and waits for the user to press `Q` when ready.
- Captures `dataset_size` frames (currently `100`) and saves each as a numbered `.jpg` file (e.g., `./data/23/0.jpg`).

**Key variables:**

| Variable | Value | Meaning |
|---|---|---|
| `DATA_DIR` | `./data` | Root folder for all training images |
| `start_class` | `23` | First class index to collect |
| `end_class` | `23` | Last class index to collect |
| `dataset_size` | `100` | Number of images to capture per class |

> `start_class` and `end_class` are both `23` — only one class is collected at a time. To collect all 25 classes, set them to `0` and `24` (skipping index `9` which is J).

---

### 2. `create_dataset.py` — Feature Extraction

**Purpose:** Processes every raw image in `./data/`, extracts hand landmark coordinates using MediaPipe, and saves the resulting feature vectors and labels into `data.pickle`.

**How it works:**

1. **MediaPipe setup:** Initialises the `HandLandmarker` Tasks API in `IMAGE` mode with a detection confidence threshold of `0.3`. Only the first detected hand is processed (`num_hands=1`) — this prevents inconsistent feature vector lengths if two hands appear.

2. **Image iteration:** Loops through every subdirectory in `./data/` (directory name = class label). For each image:
   - Reads with OpenCV, converts BGR → RGB.
   - Wraps in a `mediapipe.Image` object and runs the landmarker.

3. **Landmark extraction:** If a hand is detected, collects the `x` and `y` coordinates of all 21 hand landmarks (values are 0–1, normalised to frame size by MediaPipe).

4. **Normalisation:** Subtracts `min(x)` and `min(y)` from every coordinate. This makes the feature vector translation-invariant — the model learns hand shape, not position in frame.

5. **Feature vector:** A flat list of 42 floats (21 landmarks × 2). Appended to `data` with the directory name as its label.

6. **Saving:** Serialises `data` and `labels` into `data.pickle` with Python's `pickle` module.

**Output:** `data.pickle` — `{'data': [[float×42], ...], 'labels': ['0', '1', ...]}`

> The model also auto-downloads `hand_landmarker.task` if not present (same as the inference script).

---

### 3. `train_classifier.py` — Model Training

**Purpose:** Loads features from `data.pickle`, trains a Random Forest classifier, evaluates it, and saves the model to `model.p`.

**How it works:**

1. **Load data:** Opens `data.pickle`, converts lists to NumPy arrays.
2. **Train/test split:** 80% train / 20% test, shuffled and stratified by label so each class is proportionally represented in both splits.
3. **Training:** Fits a `RandomForestClassifier` with default hyperparameters (100 trees, Gini impurity). No tuning — the clean 42-feature input is simple enough that defaults achieve 95–100% accuracy.
4. **Evaluation:** Prints accuracy on the test set.
5. **Save:** Serialises the model to `model.p` as `{'model': <classifier>}`.

**Output:** `model.p` — the trained classifier, loaded at startup by `Hand_Sign_Classifier.py`.

---

### 4. `Hand_Sign_Classifier.py` — Browser Web App

**Purpose:** The main application. Runs a Flask web server that streams the webcam feed to a browser, detects hand signs in real time, and provides a modern UI for captions and text-to-speech.

**Architecture:**

```
Browser  ←─ MJPEG stream ──────────────────  Flask /video_feed
         ←─ JSON polling (/state, 150ms) ─── Flask /state
         ──── POST /toggle_captions ────────► Flask route
         ──── POST /speak ─────────────────► Flask route
         ──── POST /clear_caption ─────────► Flask route

Webcam → capture_loop() thread → mediapipe → model.predict() → shared state
```

**How it works:**

#### Startup
- Downloads `hand_landmarker.task` if not present.
- Loads `model.p`.
- Initialises MediaPipe `HandLandmarker` in `IMAGE` mode.
- Opens the browser automatically at `http://localhost:5000`.

#### `capture_loop()` — background thread
Runs continuously, independent of Flask:
- Reads frames from the webcam.
- Converts BGR → RGB, wraps in `mediapipe.Image`, runs the landmarker.
- If a hand is detected:
  - Draws the hand skeleton (green connections, white joints, orange-yellow fingertips) onto the frame.
  - Draws corner-bracket bounding box around the hand.
  - Extracts and normalises 42 landmark features (same method as training).
  - Calls `model.predict()` to get the predicted letter.
  - Applies the **1-second hold rule**: the same letter must be predicted for ≥1 second before it is committed to the caption.
  - Writes results to `shared` (thread-safe via `state_lock`).
- If no hand is detected for ≥1 second, appends a space to the current caption line.
- Writes the annotated frame to `output_frame` (thread-safe via `frame_lock`).

#### Flask routes

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Serves the HTML page |
| `/video_feed` | GET | MJPEG stream of annotated webcam frames |
| `/state` | GET | Returns current prediction + captions as JSON |
| `/toggle_captions` | POST | Toggles `show_captions` flag |
| `/speak` | POST | Fires TTS in a daemon thread |
| `/clear_caption` | POST | Resets both caption lines |

#### Browser UI (HTML/CSS/JS)
- Dark glassmorphism design on `#0a0a0f` background.
- Live video panel with gold border and "LIVE" badge.
- Sidebar with:
  - **Prediction card** — large animated gold letter, pops on change.
  - **Caption card** — scrolling two-line caption buffer (35 chars/line max).
  - **Captions button** — turns gold when ON.
  - **Speak Caption button** — triggers TTS.
  - **Clear caption button** — resets the buffer.
- Status pill in header shows green pulsing dot when a hand is detected.
- JS polls `/state` every 150 ms to update the UI without page refresh.

#### Text-to-speech
`tts_text()` uses `pyttsx3`: 120 wpm, full volume, voice index 1 (typically female). Runs in a daemon thread so the UI stays responsive.

**Shared state variables:**

| Key | Purpose |
|---|---|
| `predicted_character` | Currently detected ASL letter (empty string if no hand) |
| `caption_lines` | Two-element list `[previous_line, current_line]` |
| `show_captions` | Whether the caption panel is visible in the UI |
| `last_prediction` | Letter from the previous frame (used for 1-second hold check) |
| `prediction_start_time` | Timestamp when the current letter hold began |
| `no_hand_start_time` | Timestamp when the hand first left the frame |
| `max_char_per_line` | Caption line length before scrolling (35) |

---

### 5. `data.pickle` — Serialised Dataset

**Purpose:** Stores pre-processed training data produced by `create_dataset.py`.

**Format:**
```python
{
    'data':   [[float, ...], ...],  # list of 42-element feature vectors
    'labels': ['0', '1', ...]       # corresponding string class labels
}
```

Does not need to be regenerated unless new training images are collected.

---

### 6. `model.p` — Serialised Trained Model

**Purpose:** Stores the trained `RandomForestClassifier` produced by `train_classifier.py`.

**Format:**
```python
{'model': <RandomForestClassifier object>}
```

Loaded at startup by `Hand_Sign_Classifier.py`. If the scikit-learn version used to load differs from the one used to save, a warning is printed — regenerate by running `train_classifier.py` to silence it.

---

### 7. `hand_landmarker.task` — MediaPipe Model File

**Purpose:** The TensorFlow Lite model used by MediaPipe's `HandLandmarker` Tasks API to detect hand landmarks.

**How it gets there:** Downloaded automatically on first run of `Hand_Sign_Classifier.py` or `create_dataset.py` if the file is not present. Downloaded from Google's MediaPipe model repository (~8 MB).

> This file is not included in the repo. It is always downloaded fresh.

---

### 8. `sign_language.jpg` — Reference Image

A reference chart showing the ASL hand sign alphabet. Used as a visual guide during data collection to ensure correct hand poses per letter.

---

### 9. `requirements.txt` — Python Dependencies

Lists all third-party packages needed to run the project:

| Package | Pinned? | Used for |
|---|---|---|
| `opencv-python` | No | Webcam capture, image I/O, drawing overlays on frames |
| `flask` | No | Web server, MJPEG streaming, REST endpoints |
| `mediapipe==0.10.30` | **Yes** | Hand landmark detection — pinned because 0.10.30 is the oldest version available for Python 3.11 on Windows that still has the Tasks API |
| `scikit-learn` | No | Random Forest classifier, train/test split, accuracy metric |
| `numpy` | No | Array conversion for model input |
| `pyttsx3` | No | Offline text-to-speech engine |

> **Why mediapipe is pinned:** mediapipe removed the old `mp.solutions` API in 0.10.30+, and the Tasks API (replacement) has a Windows bug where it cannot find the `free` symbol in `libmediapipe.dll`. This is patched in `venv/Lib/site-packages/mediapipe/tasks/python/core/mediapipe_c_bindings.py` — if you recreate the venv, re-apply the patch (see Known Issues below).

---

## Known Issues & Fixes Applied

### 1. mediapipe `mp.solutions` removed (fixed)
`mp.solutions.hands` was removed in mediapipe 0.10.30+. Both `create_dataset.py` and `Hand_Sign_Classifier.py` were rewritten to use the new MediaPipe Tasks API (`HandLandmarker`).

### 2. mediapipe `free` symbol missing on Windows (patched)
The Tasks API's `libmediapipe.dll` does not export `free` on Windows, causing a crash on startup. The fix patches `mediapipe_c_bindings.py` inside the venv to load `free` from `ucrtbase.dll` instead:

```python
# In venv/Lib/site-packages/mediapipe/tasks/python/core/mediapipe_c_bindings.py
# Replace lines 76-78 with:
if os.name == 'nt':
    _shared_lib.free = ctypes.CDLL('ucrtbase').free
_shared_lib.free.argtypes = [ctypes.c_void_p]
_shared_lib.free.restype = None
```

> **If you recreate the venv**, this patch must be re-applied manually to the new venv.

### 3. Python version compatibility
mediapipe 0.10.x supports **Python 3.8–3.12 only**. Python 3.13 causes the same `free` symbol crash at the ctypes level and cannot be patched. Always create the venv with `py -3.11 -m venv venv`.

### 4. scikit-learn version warning
If `model.p` was saved with a different sklearn version than the one installed, a warning is printed on startup. Fix: run `python train_classifier.py` to regenerate `model.p` with the current version.

### 5. Hardcoded class range in `collect_imgs.py`
`start_class` and `end_class` are both `23`. Change these manually before collecting a full dataset (e.g., `0` to `24`, skipping `9`).
