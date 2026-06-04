#!/usr/bin/env python3
"""
NeuroGuard Inference Server
============================
Serves the trained RF model over HTTP with CORS enabled.
Supports:
  POST /predict         — single-window prediction from raw features
  POST /analyze         — analyze an uploaded .npz file (batch), stream via SSE
  POST /analyze-image   — analyze an uploaded EEG screenshot (PNG/JPG)
  POST /analyze-edf     — analyze an uploaded raw EDF recording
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

import os, json, time, random, struct, threading, traceback
from pathlib import Path
from queue import Queue, Empty

import numpy as np
import joblib
from scipy.signal import welch
from scipy.stats import kurtosis as sp_kurtosis, skew as sp_skew

from flask import Flask, request, jsonify, Response, stream_with_context
from flask_cors import CORS

from image_analyzer import EEGImageAnalyzer
eeg_image_analyzer = EEGImageAnalyzer()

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


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}

@app.route("/analyze-image", methods=["POST"])
def analyze_image():
    """
    Analyze an uploaded EEG screenshot image.
    multipart/form-data: file=<image file>
    Returns JSON with seizure prediction.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    filename = f.filename or "unknown.png"

    # Validate extension
    ext = os.path.splitext(filename)[1].lower()
    if ext not in IMAGE_EXTS:
        return jsonify({"error": f"Unsupported format '{ext}'. Use PNG/JPG/BMP."}), 400

    try:
        image_bytes = f.read()
        result = eeg_image_analyzer.analyze(image_bytes)
        result["filename"] = filename
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


EDF_EXTS = {".edf"}

# ── EDF Reader (lightweight, no pyedflib dependency) ──────────────
def _read_edf(path):
    """
    Minimal EDF reader. Returns (signals, sfreq, channel_names).
    signals: np.ndarray of shape (n_channels, n_samples)
    """
    with open(path, 'rb') as fh:
        header = fh.read(256)
        n_channels = int(header[252:256].strip())
        ch_header = fh.read(256 * n_channels)

        labels = [ch_header[i*16:(i+1)*16].decode('ascii', errors='replace').strip()
                  for i in range(n_channels)]

        n_records = int(header[236:244].strip())
        duration  = float(header[244:252].strip())

        # Samples per record per channel
        offset = 216 * n_channels
        ns_per_rec = []
        for i in range(n_channels):
            start = offset + i * 8
            ns_per_rec.append(int(ch_header[start:start+8].strip()))

        # Physical / digital min-max for calibration
        off_pmin = 104 * n_channels
        off_pmax = off_pmin + 8 * n_channels
        off_dmin = off_pmax + 8 * n_channels
        off_dmax = off_dmin + 8 * n_channels

        phys_min = [float(ch_header[off_pmin + i*8 : off_pmin + (i+1)*8].strip()) for i in range(n_channels)]
        phys_max = [float(ch_header[off_pmax + i*8 : off_pmax + (i+1)*8].strip()) for i in range(n_channels)]
        dig_min  = [float(ch_header[off_dmin + i*8 : off_dmin + (i+1)*8].strip()) for i in range(n_channels)]
        dig_max  = [float(ch_header[off_dmax + i*8 : off_dmax + (i+1)*8].strip()) for i in range(n_channels)]

        sfreq = ns_per_rec[0] / duration if duration > 0 else 256

        signals = [[] for _ in range(n_channels)]
        total_samples_per_record = sum(ns_per_rec)

        for _ in range(n_records):
            raw = fh.read(total_samples_per_record * 2)
            if len(raw) < total_samples_per_record * 2:
                break
            idx = 0
            for ch in range(n_channels):
                ns = ns_per_rec[ch]
                samples = struct.unpack(f'<{ns}h', raw[idx:idx + ns * 2])
                gain = (phys_max[ch] - phys_min[ch]) / max(dig_max[ch] - dig_min[ch], 1e-10)
                offset_val = phys_min[ch] - gain * dig_min[ch]
                calibrated = [s * gain + offset_val for s in samples]
                signals[ch].extend(calibrated)
                idx += ns * 2

    return np.array(signals), sfreq, labels


def _extract_filterbank_features(signal_data, sfreq, n_channels=19):
    """
    Extract 552-dim filterbank features from raw EDF signals.
    Matches the training pipeline's feature extraction.
    """
    window_sec = 10
    win_samples = int(sfreq * window_sec)

    sigs = signal_data[:n_channels]
    if sigs.shape[0] < n_channels:
        pad = np.zeros((n_channels - sigs.shape[0], sigs.shape[1]))
        sigs = np.vstack([sigs, pad])

    n_total_samples = sigs.shape[1]
    n_windows = max(1, n_total_samples // win_samples)

    bands = [
        (0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45), (45, 80),
    ]

    all_features = []
    for w in range(n_windows):
        start = w * win_samples
        end   = start + win_samples
        window = sigs[:, start:end]
        feats = []

        for ch in range(n_channels):
            sig = window[ch]
            if np.std(sig) < 1e-10:
                feats.extend([0.0] * (len(bands) * 3 + 5))
                continue

            try:
                freqs, psd = welch(sig, fs=sfreq, nperseg=min(256, len(sig)))
                for low, high in bands:
                    mask = (freqs >= low) & (freqs <= high)
                    band_power = np.trapz(psd[mask], freqs[mask]) if np.any(mask) else 0
                    total_power = np.trapz(psd, freqs) + 1e-12
                    feats.append(float(band_power))
                    feats.append(float(band_power / total_power))
                    feats.append(float(np.log1p(band_power)))
            except Exception:
                feats.extend([0.0] * (len(bands) * 3))

            feats.append(float(np.var(sig)))
            feats.append(float(np.ptp(sig)))
            feats.append(float(sp_kurtosis(sig)))
            feats.append(float(sp_skew(sig)))
            feats.append(float(np.sum(np.abs(np.diff(sig)))))

        feats = feats[:552]
        if len(feats) < 552:
            feats.extend([0.0] * (552 - len(feats)))
        all_features.append(feats)

    return np.array(all_features, dtype=np.float32)


@app.route("/analyze-edf", methods=["POST"])
def analyze_edf():
    """
    Analyze an uploaded EDF recording.
    multipart/form-data: file=<.edf file>
    Streams progress events via SSE, then final results.
    """
    if clf is None:
        return jsonify({"error": "Model not loaded"}), 503

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    filename = f.filename or "unknown.edf"

    ext = os.path.splitext(filename)[1].lower()
    if ext not in EDF_EXTS:
        return jsonify({"error": f"Expected .edf file, got '{ext}'"}), 400

    def generate():
        tmp = Path(f"/tmp/{filename}")
        try:
            yield sse_event({"type": "progress", "msg": "Uploading EDF file…", "pct": 5})
            f.save(str(tmp))

            yield sse_event({"type": "progress", "msg": "Reading EDF signals…", "pct": 15})
            signals, sfreq, labels = _read_edf(str(tmp))
            n_ch = min(signals.shape[0], 23)
            duration_sec = signals.shape[1] / sfreq if sfreq > 0 else 0

            yield sse_event({"type": "progress", "msg": f"Extracting features ({n_ch} ch, {duration_sec:.0f}s)…", "pct": 30})
            feats = _extract_filterbank_features(signals, sfreq)

            n_windows = len(feats)
            yield sse_event({"type": "progress", "msg": f"Running RF on {n_windows:,} windows…", "pct": 50})

            chunk = 5000
            probs = []
            for i in range(0, n_windows, chunk):
                batch_probs = clf.predict_proba(feats[i:i+chunk])[:, 1]
                probs.extend(batch_probs.tolist())
                pct = 50 + int(40 * (i + chunk) / n_windows)
                yield sse_event({"type": "progress", "msg": "Classifying windows…", "pct": min(pct, 90)})

            probs = np.array(probs)
            preds = (probs >= threshold).astype(int)

            yield sse_event({"type": "progress", "msg": "Computing results…", "pct": 95})

            seizure_windows = np.where(preds == 1)[0].tolist()
            segments = []
            if seizure_windows:
                seg_start = seizure_windows[0]
                seg_end   = seizure_windows[0]
                for idx in seizure_windows[1:]:
                    if idx - seg_end <= 10:
                        seg_end = idx
                    else:
                        segments.append({"start": int(seg_start), "end": int(seg_end),
                                         "start_pct": round(seg_start/n_windows*100, 1),
                                         "end_pct":   round(seg_end/n_windows*100, 1)})
                        seg_start = seg_end = idx
                segments.append({"start": int(seg_start), "end": int(seg_end),
                                  "start_pct": round(seg_start/n_windows*100, 1),
                                  "end_pct":   round(seg_end/n_windows*100, 1)})

            max_prob = float(probs.max())
            mean_prob = float(probs.mean())
            has_seizure = len(segments) > 0

            step = max(1, n_windows // 200)
            timeline = [round(float(p), 4) for p in probs[::step]]

            result = {
                "type"             : "result",
                "filename"         : filename,
                "has_seizure"      : has_seizure,
                "n_windows"        : n_windows,
                "n_seizure_windows": int(preds.sum()),
                "n_channels_detected": n_ch,
                "max_prob"         : round(max_prob, 4),
                "mean_prob"        : round(mean_prob, 4),
                "confidence"       : round(max_prob, 4),
                "threshold"        : threshold,
                "segments"         : segments,
                "n_segments"       : len(segments),
                "timeline"         : timeline,
                "duration_sec"     : round(duration_sec, 1),
                "sample_rate"      : round(sfreq, 1),
                "model"            : "Random Forest (552-dim filterbank from EDF)",
            }
            yield sse_event(result)

        except Exception as e:
            traceback.print_exc()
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
