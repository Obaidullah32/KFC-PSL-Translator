@"
# KFC Pakistan Sign Language (PSL) Real-Time Translator

A real-time skeleton-based Pakistan Sign Language (PSL) sign-to-text and text-to-speech web application built for KFC counter ordering. Powered by MediaPipe Tasks (Pose, Hand, and Face Landmarkers) and a 3-seed Stochastic Weight Averaging (SWA) ensemble of `AntiOverfitPSLNetV3` (1D-CNN + Bidirectional GRU + Temporal Attention + Cosine Classifier).

## Key Features
- **25 KFC Order Signs:** Recognizes menu items, quantities, and order modifiers in real time from a standard webcam.
- **64-Keypoint Body-Normalized Representation:** Extracts 2 shoulder anchors, 42 bilateral hand landmarks, and 20 lip landmarks (`192` raw coordinates expanded to `882` spatiotemporal features including local hand frames, bone vectors, mouth/chest distances, velocity, and acceleration).
- **Kinematic Disambiguation:** Resolves visually close pairs at inference time using 3D finger-curl ratios (`1` vs. `Chicken Chest Piece`) and 90th-percentile peak spatial span (`Large Fries` vs. `Regular Fries`).
- **Lightweight Browser Pipeline:** Uses `320x240` frame capture, `24`-frame temporal resampling to `64` frames, and live HTML5 canvas skeleton overlays with Web Speech API voice output.

## Project Structure
```text
KFC_PSL/
├── app.py                  # Flask backend, MediaPipe extraction, SWA ensemble & kinematic tie-breaker
├── model/
│   ├── config.json         # Class labels, sequence length (64), pose & lip landmark indices
│   └── kfc_psl_model.pt    # 3-seed SWA ensemble weights
├── templates/
│   └── index.html          # Real-time webcam UI, skeleton overlay, sentence builder & TTS
├── requirements.txt        # Python dependencies
└── .gitignore
