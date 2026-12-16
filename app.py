import os
import json
import base64
import threading
import webbrowser
import urllib.request
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from flask import Flask, render_template, request, jsonify

torch.set_num_threads(2)

app = Flask(__name__)

with open("model/config.json") as f:
    CFG = json.load(f)

CLASSES = CFG["classes"]
SEQ_LEN = CFG["seq_len"]
ACTIVE_WINDOW = 24
POSE_ANCHORS = CFG["pose_anchors"]
LIP_INDICES = CFG["lip_indices"]

HAND_EDGES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (4,8),(4,12),(4,16),(4,20),
    (5,9),(9,13),(13,17)
]

TASK_DIR = "mp_tasks"
os.makedirs(TASK_DIR, exist_ok=True)
MODELS = {
    "pose": (
        os.path.join(TASK_DIR, "pose_landmarker_lite.task"),
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
    "hand": (
        os.path.join(TASK_DIR, "hand_landmarker.task"),
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    ),
    "face": (
        os.path.join(TASK_DIR, "face_landmarker.task"),
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
    ),
}
for name, (path, url) in MODELS.items():
    if not os.path.exists(path):
        print(f"Downloading {name} task model...")
        urllib.request.urlretrieve(url, path)

pose_det = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODELS["pose"][0]),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3
    )
)
hand_det = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODELS["hand"][0]),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3
    )
)
face_det = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODELS["face"][0]),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3
    )
)

class AntiOverfitPSLNetV3(nn.Module):
    def __init__(self, input_dim=882, hidden_dim=144, num_classes=25):
        super().__init__()
        self.in_norm = nn.LayerNorm(input_dim)
        self.in_drop = nn.Dropout2d(0.25)

        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 224, kernel_size=3, padding=1),
            nn.BatchNorm1d(224),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Conv1d(224, 224, kernel_size=5, padding=2),
            nn.BatchNorm1d(224),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.gru = nn.GRU(224, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.35)
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim * 2, 96),
            nn.Tanh(),
            nn.Linear(96, 1)
        )
        self.proj_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Dropout(0.45),
            nn.Linear(hidden_dim * 4, 160),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.classifier = nn.Linear(160, num_classes, bias=False)
        self.scale = 16.0

    def forward(self, x):
        x = self.in_norm(x)
        x = self.in_drop(x.transpose(1, 2).unsqueeze(-1)).squeeze(-1).transpose(1, 2)
        c = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.gru(c)
        w = torch.softmax(self.attn(out), dim=1)
        feat = torch.cat([torch.sum(out * w, dim=1), torch.max(out, dim=1)[0]], dim=-1)
        emb = F.normalize(self.proj_head(feat), dim=-1)
        weight = F.normalize(self.classifier.weight, dim=-1)
        return self.scale * F.linear(emb, weight)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load("model/kfc_psl_model.pt", map_location=device)
ensemble_models = []
for sd in ckpt["state_dicts"]:
    m = AntiOverfitPSLNetV3(
        input_dim=ckpt["input_dim"],
        hidden_dim=ckpt["hidden_dim"],
        num_classes=ckpt["num_classes"]
    ).to(device)
    m.load_state_dict(sd)
    m.eval()
    ensemble_models.append(m)

print(f"Loaded {len(ensemble_models)} SWA ensemble models on {device}.")

frame_buffer = deque(maxlen=ACTIVE_WINDOW)
no_hand_streak = 0
frame_counter = 0
last_pred = {"sign": None, "confidence": 0.0, "top3": []}

def normalize_hands_and_lips(frame_kps):
    left_sh, right_sh = frame_kps[0, :2], frame_kps[1, :2]
    if np.linalg.norm(left_sh) > 0 and np.linalg.norm(right_sh) > 0:
        body_center = (left_sh + right_sh) / 2.0
        body_scale = max(np.linalg.norm(left_sh - right_sh), 1e-4)
    else:
        body_center = np.array([0.5, 0.5], dtype=np.float32)
        body_scale = 1.0

    normed = frame_kps.copy()
    body_mask = (normed[:44, 0] != 0) | (normed[:44, 1] != 0)
    normed[:44][body_mask, :2] = (normed[:44][body_mask, :2] - body_center) / body_scale
    normed[:44][body_mask, 2] = normed[:44][body_mask, 2] / body_scale

    lips = normed[44:64]
    lip_mask = (lips[:, 0] != 0) | (lips[:, 1] != 0)
    if np.any(lip_mask):
        lip_center = lips[lip_mask, :2].mean(axis=0)
        mouth_width = max(np.linalg.norm(lips[0, :2] - lips[10, :2]), 1e-4)
        lips[lip_mask, :2] = (lips[lip_mask, :2] - lip_center) / mouth_width
        lips[lip_mask, 2] = lips[lip_mask, 2] / mouth_width
    normed[44:64] = lips
    return normed

def engineer_features_v3(X_seq):
    N, T, _ = X_seq.shape
    pts = X_seq.reshape(N, T, 64, 3).copy()

    lh = pts[:, :, 2:23, :]
    rh = pts[:, :, 23:44, :]
    lips = pts[:, :, 44:64, :]

    lh_mask = (lh[:, :, :, 0] != 0) | (lh[:, :, :, 1] != 0)
    rh_mask = (rh[:, :, :, 0] != 0) | (rh[:, :, :, 1] != 0)

    lh_scale = np.maximum(np.linalg.norm(lh[:, :, 9, :2] - lh[:, :, 0, :2], axis=-1, keepdims=True)[..., None], 1e-3)
    rh_scale = np.maximum(np.linalg.norm(rh[:, :, 9, :2] - rh[:, :, 0, :2], axis=-1, keepdims=True)[..., None], 1e-3)

    lh_local = np.where(lh_mask[..., None], (lh - lh[:, :, 0:1, :]) / lh_scale, 0.0)
    rh_local = np.where(rh_mask[..., None], (rh - rh[:, :, 0:1, :]) / rh_scale, 0.0)

    lh_bones = np.stack([lh_local[:, :, b, :] - lh_local[:, :, a, :] for a, b in HAND_EDGES], axis=2)
    rh_bones = np.stack([rh_local[:, :, b, :] - rh_local[:, :, a, :] for a, b in HAND_EDGES], axis=2)

    mouth_anchor = np.array([0.0, -0.45], dtype=np.float32)
    chest_anchor = np.array([0.0, 0.25], dtype=np.float32)
    extra_feats = []
    for hand, h_mask in [(lh, lh_mask), (rh, rh_mask)]:
        valid = h_mask[:, :, 0]
        for pt_idx in [0, 4, 8]:
            d_mouth = np.linalg.norm(hand[:, :, pt_idx, :2] - mouth_anchor, axis=-1)
            d_chest = np.linalg.norm(hand[:, :, pt_idx, :2] - chest_anchor, axis=-1)
            extra_feats.append(np.where(valid, d_mouth, 2.0))
            extra_feats.append(np.where(valid, d_chest, 2.0))

    both_valid = lh_mask[:, :, 0] & rh_mask[:, :, 0]
    for pt_idx in [0, 4, 8]:
        d_hands = np.linalg.norm(lh[:, :, pt_idx, :2] - rh[:, :, pt_idx, :2], axis=-1)
        extra_feats.append(np.where(both_valid, d_hands, 2.0))
    extra_feats.append(lh_mask[:, :, 0].astype(np.float32))
    extra_feats.append(rh_mask[:, :, 0].astype(np.float32))

    lip_open = np.linalg.norm(lips[:, :, 5, :2] - lips[:, :, 15, :2], axis=-1)
    extra_feats.append(lip_open)

    extra_flat = np.stack(extra_feats, axis=-1)
    local_flat = np.concatenate([lh_local, rh_local], axis=2).reshape(N, T, 126)
    bones_flat = np.concatenate([lh_bones, rh_bones], axis=2).reshape(N, T, 162)

    vel = np.diff(X_seq, axis=1, prepend=X_seq[:, 0:1, :])
    acc = np.diff(vel, axis=1, prepend=vel[:, 0:1, :])

    return np.concatenate([X_seq, local_flat, bones_flat, extra_flat, vel, acc], axis=-1).astype(np.float32)

def disambiguate_confused_pairs(probs, raw_seq):
    """
    Resolves two specific geometric ambiguities using live 3D kinematics:
    1) '1' vs 'Chicken_Chest_Piece':
       - '1' has vertical index extension (tip[8] high above wrist[0]) + tightly curled middle/ring/pinky.
       - 'Chicken_Chest_Piece' brings the hand closer to the chest center [0, 0.25] with inward pointing.
    2) 'Large_Fries' vs 'Regular_Fries':
       - 'Large_Fries' exhibits larger 90th-percentile peak hand spread / vertical excursion (> 1.12 shoulder widths).
    """
    pts = raw_seq[0].reshape(SEQ_LEN, 64, 3)
    lh = pts[:, 2:23, :]
    rh = pts[:, 23:44, :]

    # Pick dominant active hand (usually right hand, fallback left)
    rh_valid = (rh[:, 0, 0] != 0) | (rh[:, 0, 1] != 0)
    lh_valid = (lh[:, 0, 0] != 0) | (lh[:, 0, 1] != 0)
    dom_hand = rh[rh_valid] if np.sum(rh_valid) >= np.sum(lh_valid) else lh[lh_valid]

    # --- Pair 1: '1' vs 'Chicken_Chest_Piece' ---
    if "1" in CLASSES and "Chicken_Chest_Piece" in CLASSES and len(dom_hand) > 0:
        idx_1 = CLASSES.index("1")
        idx_chest = CLASSES.index("Chicken_Chest_Piece")

        if probs[idx_1] + probs[idx_chest] > 0.35:
            wrist = dom_hand[:, 0, :2]
            idx_mcp, idx_tip = dom_hand[:, 5, :2], dom_hand[:, 8, :2]
            mid_mcp, mid_tip = dom_hand[:, 9, :2], dom_hand[:, 12, :2]
            ring_mcp, ring_tip = dom_hand[:, 13, :2], dom_hand[:, 16, :2]

            # Extension ratios relative to MCP-to-wrist length
            idx_ext = np.median(np.linalg.norm(idx_tip - wrist, axis=-1) / np.maximum(np.linalg.norm(idx_mcp - wrist, axis=-1), 1e-4))
            mid_ext = np.median(np.linalg.norm(mid_tip - wrist, axis=-1) / np.maximum(np.linalg.norm(mid_mcp - wrist, axis=-1), 1e-4))
            ring_ext = np.median(np.linalg.norm(ring_tip - wrist, axis=-1) / np.maximum(np.linalg.norm(ring_mcp - wrist, axis=-1), 1e-4))

            # Vertical pointing check (in normalized image coords, smaller y = higher up)
            pointing_up = np.median(idx_mcp[:, 1] - idx_tip[:, 1]) > 0.12
            other_fingers_curled = (mid_ext < 1.25) and (ring_ext < 1.20)
            # Distance of index tip to chest center [0.0, 0.25]
            dist_to_chest = np.median(np.linalg.norm(idx_tip - np.array([0.0, 0.25]), axis=-1))

            pair_mass = probs[idx_1] + probs[idx_chest]
            if pointing_up and idx_ext > 1.55 and other_fingers_curled and dist_to_chest > 0.36:
                probs[idx_1] = pair_mass * 0.88
                probs[idx_chest] = pair_mass * 0.12
            elif dist_to_chest <= 0.36 or not pointing_up:
                probs[idx_chest] = pair_mass * 0.85
                probs[idx_1] = pair_mass * 0.15

    # --- Pair 2: 'Large_Fries' vs 'Regular_Fries' ---
    if "Large_Fries" in CLASSES and "Regular_Fries" in CLASSES:
        idx_lg = CLASSES.index("Large_Fries")
        idx_rg = CLASSES.index("Regular_Fries")

        if probs[idx_lg] + probs[idx_rg] > 0.35:
            both = rh_valid & lh_valid
            if np.any(both):
                # Peak horizontal + vertical span between wrists in shoulder-width units
                span = np.linalg.norm(lh[both, 0, :2] - rh[both, 0, :2], axis=-1)
                peak_span = float(np.percentile(span, 90))
            elif len(dom_hand) > 0:
                # Single-hand vertical/horizontal excursion range across the sign
                excursion = np.ptp(dom_hand[:, 0, :2], axis=0)
                peak_span = float(np.linalg.norm(excursion)) * 1.6
            else:
                peak_span = 1.0

            pair_mass = probs[idx_lg] + probs[idx_rg]
            if peak_span > 1.12:
                probs[idx_lg] = pair_mass * 0.86
                probs[idx_rg] = pair_mass * 0.14
            else:
                probs[idx_rg] = pair_mass * 0.86
                probs[idx_lg] = pair_mass * 0.14

    return probs

@app.route("/")
def index():
    return render_template("index.html", classes=CLASSES)

@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    global frame_counter, last_pred, no_hand_streak
    frame_counter += 1

    payload = request.json
    img_b64 = payload["image"].split(",")[1]
    flip_cam = bool(payload.get("flip_cam", False))

    img_bytes = np.frombuffer(base64.b64decode(img_b64), np.uint8)
    frame = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    if flip_cam:
        frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    shoulders = np.zeros((2, 3), dtype=np.float32)
    lh = np.zeros((21, 3), dtype=np.float32)
    rh = np.zeros((21, 3), dtype=np.float32)
    lips = np.zeros((20, 3), dtype=np.float32)

    pose_visible = False
    arms_raw = []
    pose_res = pose_det.detect(mp_img)
    if pose_res.pose_landmarks:
        pose_visible = True
        lms = pose_res.pose_landmarks[0]
        for i, idx in enumerate(POSE_ANCHORS):
            shoulders[i] = [lms[idx].x, lms[idx].y, lms[idx].z]
        arms_raw = [[float(lms[idx].x), float(lms[idx].y)] for idx in [11, 12, 13, 14, 15, 16]]

    hand_res = hand_det.detect(mp_img)
    hands_visible = bool(hand_res.hand_landmarks)
    hands_raw = []
    if hand_res.hand_landmarks and hand_res.handedness:
        for h_lms, h_info in zip(hand_res.hand_landmarks, hand_res.handedness):
            coords = np.array([[lm.x, lm.y, lm.z] for lm in h_lms], dtype=np.float32)
            label = h_info[0].category_name
            hands_raw.append({
                "label": label,
                "pts": [[float(lm.x), float(lm.y)] for lm in h_lms]
            })
            if label == "Left":
                lh = coords
            else:
                rh = coords

    face_res = face_det.detect(mp_img)
    lips_raw = []
    if face_res.face_landmarks:
        f_lms = face_res.face_landmarks[0]
        for i, idx in enumerate(LIP_INDICES):
            lips[i] = [f_lms[idx].x, f_lms[idx].y, f_lms[idx].z]
            lips_raw.append([float(f_lms[idx].x), float(f_lms[idx].y)])

    landmarks_payload = {
        "arms": arms_raw,
        "hands": hands_raw,
        "lips": lips_raw,
        "pose_ok": pose_visible,
        "hands_ok": hands_visible
    }

    if not hands_visible:
        no_hand_streak += 1
        if no_hand_streak >= 6 and len(frame_buffer) > 0:
            frame_buffer.clear()
            last_pred = {"sign": None, "confidence": 0.0, "top3": []}
        return jsonify({
            "sign": None,
            "confidence": 0.0,
            "top3": [],
            "buffer": len(frame_buffer),
            "target": ACTIVE_WINDOW,
            "landmarks": landmarks_payload
        })

    no_hand_streak = 0
    kps = normalize_hands_and_lips(np.vstack([shoulders, lh, rh, lips])).flatten()
    frame_buffer.append(kps)

    if len(frame_buffer) < ACTIVE_WINDOW:
        return jsonify({
            "sign": None,
            "confidence": 0.0,
            "top3": [],
            "buffer": len(frame_buffer),
            "target": ACTIVE_WINDOW,
            "landmarks": landmarks_payload
        })

    if frame_counter % 2 == 0 or last_pred["sign"] is None:
        arr = np.array(frame_buffer, dtype=np.float32)
        idx_64 = np.linspace(0, len(arr) - 1, SEQ_LEN).astype(int)
        raw_seq = arr[idx_64][None, :, :]

        feat_seq = engineer_features_v3(raw_seq)
        seq_tensor = torch.tensor(feat_seq, dtype=torch.float32, device=device)

        with torch.no_grad():
            probs = sum(torch.softmax(m(seq_tensor), dim=1)[0].cpu().numpy() for m in ensemble_models) / len(ensemble_models)

        probs = disambiguate_confused_pairs(probs, raw_seq)

        top_indices = np.argsort(probs)[::-1][:3]
        top3 = [{"sign": CLASSES[i].replace("_", " "), "conf": float(probs[i])} for i in top_indices]
        top_idx = int(top_indices[0])
        last_pred = {
            "sign": CLASSES[top_idx].replace("_", " "),
            "confidence": float(probs[top_idx]),
            "top3": top3
        }

    return jsonify({
        **last_pred,
        "buffer": len(frame_buffer),
        "target": ACTIVE_WINDOW,
        "landmarks": landmarks_payload
    })

@app.route("/reset_buffer", methods=["POST"])
def reset_buffer():
    global last_pred, no_hand_streak
    frame_buffer.clear()
    no_hand_streak = 0
    last_pred = {"sign": None, "confidence": 0.0, "top3": []}
    return jsonify({"status": "cleared"})

if __name__ == "__main__":
    url = "http://127.0.0.1:5000"
    print("\n" + "=" * 54)
    print("  KFC PSL Translator Ready!")
    print(f"  Open in browser (Ctrl + Click): {url}")
    print("=" * 54 + "\n")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(debug=False, host="127.0.0.1", port=5000)