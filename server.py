#!/usr/bin/env python3
"""
NeuroGuard Inference Server
============================
Serves the trained RF model over HTTP with CORS enabled.
Supports:
  POST /predict         — single-window prediction from raw features
  POST /analyze         — analyze an uploaded .npz file (batch), stream via SSE
  GET  /stream          — SSE stream of simulated live EEG predictions (for demo)
  GET  /metrics         — return rf_metrics.json for the dashboard
  GET  /health          — health check

Run on EC2:
    cd ~/EEG-preprocess
    pip install flask flask-cors joblib numpy
    python3 server.py

Then expose port 5000 in your EC2 security group and access via:
    http://<EC2-PUBLIC-IP>:5000
"""

import os, json, time, random, threading
from pathlib import Path
from queue import Queue, Empty

import numpy as np
import joblib

from flask import Flask, request, jsonify, Response, stream_with_context
from flask_cors import CORS

# ── Paths ──────────────────────────────────────────────────────────
MODEL_PATH   = Path("./models/rf_seizure_detector.pkl")
METRICS_PATH = Path("./models/rf_metrics.json")
THRESH_PATH  = Path("./models/rf_threshold.json")

app = Flask(__name__)
CORS(app)   # allow all origins (needed for local frontend → EC2 API)

# ── Load model at startup ──────────────────────────────────────────
clf       = None
threshold = 0.5
metrics   = {}

def load_model():
    global clf, threshold, metrics
    if MODEL_PATH.exists():
        print("[server] Loading RF model…", flush=True)
        clf = joblib.load(MODEL_PATH)
        print("[server] Model loaded ✓", flush=True)
    else:
        print("[server] ⚠  Model not found — run training/train_rf.py first")

    if THRESH_PATH.exists():
        threshold = json.loads(THRESH_PATH.read_text())["threshold"]
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text())

load_model()


# ── SSE helper ─────────────────────────────────────────────────────
def sse_event(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


# ═══════════════════════════════════════════════════════════════════
# ENDPOINTS
# ═══════════════════════════════════════════════════════════════════

@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": clf is not None,
        "threshold": threshold,
    })


@app.route("/metrics")
def get_metrics():
    """Return model performance metrics for the dashboard."""
    if metrics:
        return jsonify(metrics)
    if METRICS_PATH.exists():
        return jsonify(json.loads(METRICS_PATH.read_text()))
    return jsonify({"error": "metrics not found"}), 404


@app.route("/predict", methods=["POST"])
def predict():
    """
    Single-window prediction.
    Body: { "features": [552 floats] }
    Returns: { "seizure_prob": 0.87, "prediction": 1, "label": "Seizure" }
    """
    if clf is None:
        return jsonify({"error": "Model not loaded"}), 503

    data = request.get_json(force=True)
    feats = np.array(data["features"], dtype=np.float32).reshape(1, -1)

    # Pad / truncate to 552
    if feats.shape[1] < 552:
        feats = np.pad(feats, ((0,0),(0, 552 - feats.shape[1])))
    feats = feats[:, :552]

    prob = float(clf.predict_proba(feats)[0, 1])
    pred = int(prob >= threshold)

    return jsonify({
        "seizure_prob" : round(prob, 4),
        "prediction"   : pred,
        "label"        : "Seizure" if pred else "Normal",
        "threshold"    : threshold,
    })


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Analyze an uploaded .npz file (batch inference, streamed via SSE).
    multipart/form-data: file=<.npz file>
    Streams progress events, then final results.
    """
    if clf is None:
        return jsonify({"error": "Model not loaded"}), 503

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    filename = f.filename or "unknown"

    def generate():
        try:
            # Load npz
            yield sse_event({"type": "progress", "msg": "Loading file…", "pct": 5})
            tmp = Path(f"/tmp/{filename}")
            f.save(str(tmp))
            data = np.load(tmp, allow_pickle=True)

            # Extract features
            yield sse_event({"type": "progress", "msg": "Extracting features…", "pct": 20})
            if "filterbank_features" in data:
                feats = data["filterbank_features"].astype(np.float32)
                labs_true = data.get("snn_labels", np.zeros(len(feats))).astype(int)
            elif "snn_features" in data:
                feats = data["snn_features"].astype(np.float32)
                labs_true = data.get("snn_labels", np.zeros(len(feats))).astype(int)
            else:
                yield sse_event({"type": "error", "msg": "No features found in file"})
                return

            # Pad/truncate to 552
            if feats.shape[1] < 552:
                feats = np.pad(feats, ((0,0),(0, 552 - feats.shape[1])))
            feats = feats[:, :552]

            n_windows = len(feats)
            yield sse_event({"type": "progress", "msg": f"Running RF on {n_windows:,} windows…", "pct": 40})

            # Batch predict in chunks (stream progress)
            chunk = 5000
            probs = []
            for i in range(0, n_windows, chunk):
                batch_probs = clf.predict_proba(feats[i:i+chunk])[:, 1]
                probs.extend(batch_probs.tolist())
                pct = 40 + int(50 * (i + chunk) / n_windows)
                yield sse_event({"type": "progress", "msg": "Classifying windows…", "pct": min(pct, 90)})

            probs = np.array(probs)
            preds = (probs >= threshold).astype(int)

            yield sse_event({"type": "progress", "msg": "Computing results…", "pct": 95})

            # Identify seizure windows + timeline
            seizure_windows = np.where(preds == 1)[0].tolist()
            # Merge into contiguous segments (±10 window tolerance)
            segments = []
            if seizure_windows:
                start = seizure_windows[0]
                end   = seizure_windows[0]
                for idx in seizure_windows[1:]:
                    if idx - end <= 10:
                        end = idx
                    else:
                        segments.append({"start": int(start), "end": int(end),
                                         "start_pct": round(start/n_windows*100, 1),
                                         "end_pct":   round(end/n_windows*100, 1)})
                        start = end = idx
                segments.append({"start": int(start), "end": int(end),
                                  "start_pct": round(start/n_windows*100, 1),
                                  "end_pct":   round(end/n_windows*100, 1)})

            max_prob = float(probs.max())
            mean_prob = float(probs.mean())
            has_seizure = len(segments) > 0

            # Per-window timeline (downsampled to 200 pts for the chart)
            step = max(1, n_windows // 200)
            timeline = [round(float(p), 4) for p in probs[::step]]

            result = {
                "type"         : "result",
                "filename"     : filename,
                "has_seizure"  : has_seizure,
                "n_windows"    : n_windows,
                "n_seizure_windows": int(preds.sum()),
                "max_prob"     : round(max_prob, 4),
                "mean_prob"    : round(mean_prob, 4),
                "confidence"   : round(max_prob, 4),
                "threshold"    : threshold,
                "segments"     : segments,
                "n_segments"   : len(segments),
                "timeline"     : timeline,
                "model"        : "Random Forest (552-dim filterbank)",
            }
            yield sse_event(result)

        except Exception as e:
            yield sse_event({"type": "error", "msg": str(e)})
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    return Response(
        stream_with_context(generate()),
        content_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )


@app.route("/stream")
def live_stream():
    """
    SSE endpoint for real-time (simulated) EEG monitoring.
    Sends one prediction event per second.
    The frontend connects to this on "Start Monitor".

    In a real deployment, replace the simulation with actual EEG windowing.
    """
    def generate():
        # Replay some patterns: mostly normal, occasional seizure bursts
        t = 0
        in_seizure = False
        seizure_remaining = 0
        cooldown = 0

        while True:
            t += 1
            time.sleep(1.0)

            # State machine: normal → seizure → normal
            if in_seizure:
                seizure_remaining -= 1
                prob = random.uniform(0.72, 0.97)
                if seizure_remaining <= 0:
                    in_seizure = False
                    cooldown = random.randint(20, 45)
            elif cooldown > 0:
                cooldown -= 1
                prob = random.uniform(0.01, 0.08)
            else:
                # Random chance of seizure onset (~3% per second)
                if random.random() < 0.03:
                    in_seizure = True
                    seizure_remaining = random.randint(4, 12)
                    prob = random.uniform(0.65, 0.90)
                else:
                    prob = random.uniform(0.005, 0.06)

            pred = int(prob >= threshold)
            yield sse_event({
                "type"         : "prediction",
                "t"            : t,
                "seizure_prob" : round(prob, 4),
                "prediction"   : pred,
                "label"        : "Seizure" if pred else "Normal",
                "threshold"    : threshold,
            })

    return Response(
        stream_with_context(generate()),
        content_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection"   : "keep-alive",
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n[server] Starting NeuroGuard server on http://0.0.0.0:{port}")
    print(f"[server] Model: {'✓ loaded' if clf else '✗ NOT loaded — train first!'}")
    print(f"[server] Threshold: {threshold:.2f}\n")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
