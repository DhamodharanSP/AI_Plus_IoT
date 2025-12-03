"""
face_esp_integration.py

Usage:
    python face_esp_integration.py --cams 0,1 --esp http://10.201.4.219 --threshold 0.6

Features:
 - Loads known faces from ./known_faces (same behavior as your original code)
 - Supports multiple camera indexes (0,1,...)
 - Displays OpenCV windows with bounding boxes, name and score
 - Sends POST alerts to ESP32 server at /set with payload:
     { "id": <1..4>, "level": <1..10>, "volume": <0..10>, "flag": true/false }
 - Plays local beep on detection (cross-platform)
 - Detection cooldown per camera to avoid repeated POST spam (default 5 seconds)
"""

import os
import cv2
import torch
import numpy as np
import threading
import argparse
import time
import json
from datetime import datetime
from facenet_pytorch import InceptionResnetV1, MTCNN
from sklearn.metrics.pairwise import cosine_similarity

# network requests
try:
    import requests
except Exception as e:
    print("requests module is required. Install with: pip install requests")
    raise

# optional sound support
try:
    import winsound  # Windows beep
    _HAS_WINSOUND = True
except Exception:
    _HAS_WINSOUND = False
try:
    import simpleaudio as sa
    _HAS_SIMPLEAUDIO = True
except Exception:
    _HAS_SIMPLEAUDIO = False

# ---------------- Configuration ----------------
DEFAULT_ESP_URL = "http://10.201.4.219"   # given by you
ESP_ENDPOINT = "/set"

# Map camera index -> ESP set id (1..4). Adjust as needed.
CAM_TO_ESP_ID = {
    0: 1,
    1: 2,
    2: 3,
    3: 4
}

DETECTION_COOLDOWN_SECS = 5.0  # seconds between alerts per camera (to avoid spamming)
DEFAULT_VOLUME = 8             # 0..10
# ------------------------------------------------

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Using device: {device}")

mtcnn = MTCNN(keep_all=True, device=device)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# --------------------------- Known Faces ---------------------------
def load_known_faces(folder_path):
    known_embeddings, known_names = [], []
    if not os.path.exists(folder_path):
        print(f"[WARN] Known faces folder not found: {folder_path}")
        return known_embeddings, known_names

    for filename in sorted(os.listdir(folder_path)):
        if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
            path = os.path.join(folder_path, filename)
            image = cv2.imread(path)
            if image is None:
                print(f"[WARN] Failed to read: {path}")
                continue
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            boxes, _ = mtcnn.detect(image_rgb)
            if boxes is not None:
                # take first face (if multiple)
                box = boxes[0]
                face_tensor = extract_face(image_rgb, box)
                if face_tensor is not None:
                    embedding = compute_embedding(face_tensor)
                    if embedding is not None:
                        known_embeddings.append(embedding)
                        known_names.append(os.path.splitext(filename)[0])
                        print(f"[INFO] Loaded known face: {filename}")
            else:
                print(f"[WARN] No face detected in: {path}")
    print(f"[INFO] Known faces loaded: {len(known_names)}")
    return known_embeddings, known_names

def extract_face(image, box):
    x1, y1, x2, y2 = [max(0, int(c)) for c in box]
    h, w = image.shape[:2]
    # clamp
    x1, y1 = min(max(0, x1), w-1), min(max(0, y1), h-1)
    x2, y2 = min(max(0, x2), w-1), min(max(0, y2), h-1)
    face = image[y1:y2, x1:x2]
    if face.size == 0:
        return None
    face_resized = cv2.resize(face, (160, 160))
    face_tensor = torch.tensor(face_resized).permute(2,0,1).unsqueeze(0).float()/255.0
    return face_tensor.to(device)

def compute_embedding(face_tensor):
    with torch.no_grad():
        emb = resnet(face_tensor).cpu().numpy().flatten()
    return emb

def recognize_faces(image, known_embeddings, known_names, threshold=0.45):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    boxes, _ = mtcnn.detect(image_rgb)
    results = []
    if boxes is not None:
        for box in boxes:
            face_tensor = extract_face(image_rgb, box)
            if face_tensor is None:
                continue
            embedding = compute_embedding(face_tensor)
            if len(known_embeddings) == 0:
                # no known faces; treat everything as Unknown
                results.append(("Unknown", 0.0, box))
                continue
            sims = [cosine_similarity([embedding],[k])[0,0] for k in known_embeddings]
            idx = int(np.argmax(sims))
            score = float(sims[idx])
            name = known_names[idx] if score > threshold else "Unknown"
            results.append((name, score, box))
    return results

# --------------------------- Sound / Alert ---------------------------
def play_beep(volume=8, duration_ms=200):
    """
    cross-platform small beep. volume 0..10 (best-effort).
    On Windows uses winsound.Beep if available.
    Else uses simpleaudio to play a generated sine wave if available.
    Otherwise it's a no-op (prints).
    """
    try:
        vol = int(max(0, min(10, volume)))
    except:
        vol = 5
    if _HAS_WINSOUND:
        freq = 600 + vol * 40  # frequency scales with volume
        winsound.Beep(freq, duration_ms)
    elif _HAS_SIMPLEAUDIO:
        fs = 44100
        seconds = duration_ms / 1000.0
        t = np.linspace(0, seconds, int(fs * seconds), False)
        freq = 600 + vol * 40
        note = np.sin(freq * t * 2 * np.pi)
        audio = note * (2**15 - 1) / np.max(np.abs(note))
        audio = audio.astype(np.int16)
        try:
            play_obj = sa.play_buffer(audio, 1, 2, fs)
            play_obj.wait_done()
        except Exception:
            pass
    else:
        # last fallback
        print("[SOUND] Beep (volume {})".format(vol))

# --------------------------- ESP Communication ---------------------------
def send_esp_alert(esp_base_url, esp_id, level=3, volume=DEFAULT_VOLUME, flag=True, timeout=1.5):
    """
    Send POST to ESP32. Called in a separate thread to avoid blocking capture loop.
    esp_base_url should be like 'http://10.201.4.219'
    endpoint is POST to /set
    """
    url = esp_base_url.rstrip('/') + ESP_ENDPOINT
    payload = {
        "id": int(esp_id),
        "level": int(max(1, min(10, level))),
        "volume": int(max(0, min(10, volume))),
        "flag": bool(flag)
    }
    headers = {"Content-Type": "application/json"}
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=timeout)
        print(f"[ESP] POST {url} -> status {r.status_code} payload={payload}")
    except Exception as e:
        print(f"[ESP] Failed to send alert to {url}: {e}")

def send_esp_alert_async(esp_base_url, esp_id, level=3, volume=DEFAULT_VOLUME, flag=True):
    t = threading.Thread(target=send_esp_alert, args=(esp_base_url, esp_id, level, volume, flag))
    t.daemon = True
    t.start()

# --------------------------- Utilities ---------------------------
def score_to_level(score):
    """
    Convert similarity score (0..1) -> discrete level 1..10 for ESP.
    Heuristic:
     - >=0.90 -> level 9
     - >=0.80 -> level 7
     - >=0.70 -> level 5
     - >=0.60 -> level 3
     - else -> 1
    """
    if score >= 0.92:
        return 9
    if score >= 0.85:
        return 7
    if score >= 0.75:
        return 5
    if score >= 0.65:
        return 3
    return 1

# --------------------------- Main multi-camera loop ---------------------------
def process_cameras(camera_indexes, known_embeddings, known_names, esp_url,
                    threshold=0.6, cooldown=DETECTION_COOLDOWN_SECS, volume=DEFAULT_VOLUME):
    # initialize captures
    caps = {}
    last_alert_time = {}  # per camera index
    win_names = {}

    for ci in camera_indexes:
        cap = cv2.VideoCapture(ci)
        if not cap.isOpened():
            print(f"[ERROR] Camera {ci} could not be opened.")
            continue
        # set reasonable resolution (optional)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        caps[ci] = cap
        last_alert_time[ci] = 0.0
        win_name = f"cam_{ci}"
        win_names[ci] = win_name
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        print(f"[INFO] Started camera {ci} -> window {win_name}")

    if len(caps) == 0:
        print("[ERROR] No cameras available. Exiting.")
        return

    try:
        while True:
            for ci, cap in list(caps.items()):
                ret, frame = cap.read()
                if not ret or frame is None:
                    # try reconnect once
                    print(f"[WARN] Empty frame from cam {ci}. Reopening...")
                    cap.release()
                    newcap = cv2.VideoCapture(ci)
                    caps[ci] = newcap
                    continue

                results = recognize_faces(frame, known_embeddings, known_names, threshold=threshold)

                # draw boxes & text
                if results:
                    for (name, score, box) in results:
                        x1, y1, x2, y2 = [int(c) for c in box]
                        # clamp
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = max(0, x2), max(0, y2)
                        color = (0,255,0) if name != "Unknown" else (0,165,255)
                        cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                        label = f"{name} {score:.2f}"
                        cv2.putText(frame, label, (x1, max(15, y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                        # Decide whether to send alert
                        send_alert = False
                        if name != "Unknown":
                            send_alert = True
                        # Optionally, if you want to treat "Unknown" as suspicious, set send_alert=True here.

                        now = time.time()
                        if send_alert and (now - last_alert_time.get(ci, 0)) >= cooldown:
                            # Map camera index to esp id
                            esp_id = CAM_TO_ESP_ID.get(ci, None)
                            if esp_id is None:
                                print(f"[WARN] No ESP mapping for camera {ci}. Skipping ESP POST.")
                            else:
                                # compute level from score
                                level = score_to_level(score)
                                print(f"[ALERT] cam={ci} name={name} score={score:.3f} -> esp_id={esp_id} level={level}")
                                send_esp_alert_async(esp_url, esp_id, level=level, volume=volume, flag=True)
                                # play sound locally
                                play_beep(volume=volume, duration_ms=200)
                                last_alert_time[ci] = now

                # show timestamp
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                cv2.putText(frame, f"{ts}", (8, frame.shape[0]-8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1)

                cv2.imshow(win_names[ci], frame)

            # global key handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("[INFO] Quit pressed. Exiting.")
                break
            # allow small sleep to reduce CPU
            time.sleep(0.01)

    finally:
        print("[INFO] Releasing cameras and closing windows.")
        for cap in caps.values():
            try:
                cap.release()
            except:
                pass
        cv2.destroyAllWindows()

# --------------------------- CLI ---------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Face recognition -> ESP32 alert bridge")
    parser.add_argument("--cams", type=str, default="0", help="Comma separated camera indexes, e.g. '0,1'")
    parser.add_argument("--esp", type=str, default=DEFAULT_ESP_URL, help="Base URL of ESP32 server (e.g. http://10.201.4.219)")
    parser.add_argument("--known", type=str, default="./known_faces", help="Folder containing known face images")
    parser.add_argument("--threshold", type=float, default=0.6, help="Similarity threshold (0..1) for recognition -> name assignment")
    parser.add_argument("--cooldown", type=float, default=DETECTION_COOLDOWN_SECS, help="Seconds between alerts per camera")
    parser.add_argument("--volume", type=int, default=DEFAULT_VOLUME, help="Local beep volume / ESP payload volume 0..10")
    args = parser.parse_args()

    cam_list = []
    for tok in args.cams.split(','):
        tok = tok.strip()
        if tok == '':
            continue
        try:
            cam_list.append(int(tok))
        except:
            print(f"[WARN] Invalid camera index: {tok}")

    if len(cam_list) == 0:
        print("[ERROR] No valid camera indexes provided. Exiting.")
        exit(1)

    known_embeddings, known_names = load_known_faces(args.known)

    print("[INFO] Starting processing. Press 'q' in any window to stop.")
    process_cameras(cam_list, known_embeddings, known_names, args.esp,
                    threshold=args.threshold, cooldown=args.cooldown, volume=args.volume)
