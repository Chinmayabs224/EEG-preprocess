#!/usr/bin/env python3
"""
EEG Image Analyzer for NeuroGuard
==================================
Analyzes uploaded EEG signal screenshots/photos for seizure detection.

Pipeline:
  1. Load image & detect background type (green-grid vs white vs other)
  2. Isolate signal traces with adaptive masking
  3. Segment into individual channel strips
  4. Extract waveform y-coordinates per channel
  5. Divide each waveform into temporal windows
  6. Compute per-window features (amplitude, frequency, peaks, entropy,
     inter-channel correlation, line-length)
  7. Score each window relative to baseline → seizure probability
  8. Return overall prediction with per-window timeline

Usage:
    from image_analyzer import EEGImageAnalyzer
    analyzer = EEGImageAnalyzer()
    result = analyzer.analyze(image_bytes)
"""

import numpy as np
import cv2
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks


class EEGImageAnalyzer:
    """Analyze EEG signal screenshots for seizure patterns."""

    CHANNELS = [
        "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
        "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
        "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
        "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
        "FZ-CZ", "CZ-PZ",
    ]

    def analyze(self, image_data):
        """
        Full analysis pipeline.

        Args:
            image_data: bytes (raw file content) or str (file path)

        Returns:
            dict with prediction results compatible with the dashboard
        """
        img = self._load(image_data)
        h, w = img.shape[:2]

        # Detect channel count & crop label margin
        n_ch = self._detect_channels(img)
        margin = self._find_margin(img)
        signal_img = img[:, margin:]

        # Detect background type for adaptive extraction
        bg_type = self._detect_background(signal_img)

        # Segment into per-channel strips
        strips = self._segment(signal_img, n_ch)

        # Extract waveform from each strip using adaptive method
        waveforms = [self._extract_waveform(s, bg_type) for s in strips]

        # Temporal window analysis
        n_win = 25  # divide timeline into 25 windows
        win_probs, win_details = self._score_windows(waveforms, n_win)

        # Build result
        return self._build_result(waveforms, win_probs, win_details, n_ch, n_win)

    # ── Loading ────────────────────────────────────────────────────
    def _load(self, data):
        if isinstance(data, str):
            img = cv2.imread(data)
        elif isinstance(data, bytes):
            arr = np.frombuffer(data, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        else:
            raise ValueError(f"Unsupported type: {type(data)}")
        if img is None:
            raise ValueError("Could not decode image")
        return img

    # ── Background detection ───────────────────────────────────────
    def _detect_background(self, img):
        """
        Detect background type: 'green_grid', 'white', or 'other'.
        This adapts the waveform extraction strategy.
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Check for green grid
        green_mask = (hsv[:, :, 0] > 30) & (hsv[:, :, 0] < 85) & (hsv[:, :, 1] > 30)
        green_ratio = np.sum(green_mask) / green_mask.size

        # Check for white/light background
        white_ratio = np.sum(gray > 200) / gray.size

        if green_ratio > 0.15:
            return 'green_grid'
        elif white_ratio > 0.5:
            return 'white'
        else:
            return 'other'

    # ── Channel detection ──────────────────────────────────────────
    def _detect_channels(self, img):
        """Estimate number of EEG channels from horizontal structure."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        # Average the left 10% to see channel rows
        col_avg = np.mean(gray[:, : max(1, w // 10)], axis=1)
        # Smooth
        col_avg = uniform_filter1d(col_avg.astype(float), size=3)
        grad = np.abs(np.diff(col_avg))
        grad_smooth = uniform_filter1d(grad, size=5)
        peaks, _ = find_peaks(
            grad_smooth,
            height=np.mean(grad_smooth) + 0.5 * np.std(grad_smooth),
            distance=max(1, h // 30),
        )
        n = max(len(peaks), 1)
        # Clamp to reasonable range
        return min(max(n, 8), 24)

    # ── Margin detection ───────────────────────────────────────────
    def _find_margin(self, img):
        """Detect left label margin width."""
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Scan columns from left; label area has lots of text (dark px)
        col_darkness = []
        for x in range(min(w, w // 4)):
            col = gray[:, x]
            col_darkness.append(np.sum(col < 100))
        if not col_darkness:
            return int(w * 0.06)
        # Find where darkness drops off → end of labels
        arr = np.array(col_darkness, dtype=float)
        arr = uniform_filter1d(arr, size=5)
        threshold = np.mean(arr) * 0.5
        margin = 0
        for x in range(len(arr) - 1, 0, -1):
            if arr[x] > threshold:
                margin = x + 5
                break
        return min(max(margin, int(w * 0.04)), int(w * 0.15))

    # ── Segmentation ───────────────────────────────────────────────
    def _segment(self, img, n_ch):
        h = img.shape[0]
        ch_h = h // n_ch
        return [img[i * ch_h : (i + 1) * ch_h, :].copy() for i in range(n_ch)]

    # ── Waveform extraction ────────────────────────────────────────
    def _extract_waveform(self, strip, bg_type='green_grid'):
        """
        Extract the EEG trace from a channel strip.
        Uses adaptive masking based on detected background type.
        """
        h, w = strip.shape[:2]
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)

        if bg_type == 'green_grid':
            # Green grid: signal = NOT green AND NOT too bright
            green = (hsv[:, :, 0] > 30) & (hsv[:, :, 0] < 85) & (hsv[:, :, 1] > 30)
            bright = gray > 220
            signal_mask = (~green) & (~bright) & (gray < 210)
        elif bg_type == 'white':
            # White background: signal = dark pixels (the traces)
            signal_mask = gray < 140
            # Also include medium-dark colored pixels
            dark_colored = (hsv[:, :, 2] < 180) & (hsv[:, :, 1] > 10)
            signal_mask = signal_mask | dark_colored
        else:
            # Generic: anything that's not too bright
            signal_mask = gray < 180
            # Exclude very uniform areas (backgrounds)
            local_var = cv2.blur((gray.astype(float) ** 2), (5, 5)) - \
                        cv2.blur(gray.astype(float), (5, 5)) ** 2
            signal_mask = signal_mask & (local_var > 5)

        waveform = np.full(w, h / 2.0)
        for x in range(w):
            col = signal_mask[:, x]
            ys = np.where(col)[0]
            if len(ys) >= 1:
                # Use weighted centroid for more accurate trace following
                if len(ys) >= 3:
                    # Weight by intensity (darker = stronger signal)
                    weights = 255 - gray[ys, x].astype(float)
                    weights = np.maximum(weights, 1)
                    waveform[x] = np.average(ys, weights=weights)
                else:
                    waveform[x] = np.mean(ys)

        # Smooth tiny noise
        waveform = uniform_filter1d(waveform, size=3)
        # Centre around zero
        waveform = waveform - np.mean(waveform)
        return waveform

    # ── Feature computation helpers ────────────────────────────────
    @staticmethod
    def _line_length(seg):
        """Sum of absolute successive differences — sensitive to complexity."""
        return np.sum(np.abs(np.diff(seg)))

    @staticmethod
    def _spectral_entropy(seg):
        """Approximate spectral entropy from the power spectrum."""
        if len(seg) < 8:
            return 0.0
        fft_vals = np.abs(np.fft.rfft(seg))
        psd = fft_vals ** 2
        psd_norm = psd / (np.sum(psd) + 1e-12)
        psd_norm = psd_norm[psd_norm > 0]
        return -np.sum(psd_norm * np.log2(psd_norm + 1e-12))

    # ── Window scoring ─────────────────────────────────────────────
    def _score_windows(self, waveforms, n_win):
        """Score each temporal window across all channels."""
        wave_len = len(waveforms[0])
        win_sz = wave_len // n_win

        # First pass: gather per-window, per-channel raw stats
        all_amps = []
        all_line_lens = []
        for wf in waveforms:
            for w in range(n_win):
                seg = wf[w * win_sz : (w + 1) * win_sz]
                all_amps.append(np.var(seg))
                all_line_lens.append(self._line_length(seg))

        # Baseline values (median across all channel-windows)
        baseline_amp = np.median(all_amps) if all_amps else 1.0
        baseline_amp = max(baseline_amp, 1e-6)
        baseline_ll = np.median(all_line_lens) if all_line_lens else 1.0
        baseline_ll = max(baseline_ll, 1e-6)

        win_probs = []
        win_details = []

        for w in range(n_win):
            ch_scores = []
            ch_segments = []

            for wf in waveforms:
                seg = wf[w * win_sz : (w + 1) * win_sz]
                ch_segments.append(seg)
                if len(seg) < 4:
                    ch_scores.append(0.0)
                    continue

                amp = np.var(seg)
                ptp = np.ptp(seg)
                ll = self._line_length(seg)
                entropy = self._spectral_entropy(seg)

                # Zero-crossing rate
                signs = np.sign(seg)
                zcr = np.sum(np.diff(signs) != 0) / len(seg)

                # Peak rate (local maxima)
                diff1 = np.diff(seg)
                if len(diff1) > 1:
                    peaks_n = np.sum((diff1[:-1] > 0) & (diff1[1:] < 0))
                    peak_rate = peaks_n / len(seg)
                else:
                    peak_rate = 0

                # Score this channel-window relative to baseline
                amp_ratio = amp / baseline_amp
                ll_ratio = ll / baseline_ll

                score = 0.0

                # ── High amplitude → seizure indicator ──
                if amp_ratio > 3.5:
                    score += 0.35
                elif amp_ratio > 2.0:
                    score += 0.22
                elif amp_ratio > 1.3:
                    score += 0.10

                # ── High zero-crossing rate → fast oscillations ──
                if zcr > 0.25:
                    score += 0.18
                elif zcr > 0.15:
                    score += 0.10

                # ── High peak rate → rhythmic activity ──
                if peak_rate > 0.12:
                    score += 0.18
                elif peak_rate > 0.06:
                    score += 0.10

                # ── Line length (signal complexity) ──
                if ll_ratio > 3.0:
                    score += 0.15
                elif ll_ratio > 1.8:
                    score += 0.08

                # ── Spectral entropy (broadband = seizure) ──
                if entropy > 3.5:
                    score += 0.12
                elif entropy > 2.5:
                    score += 0.06

                # ── Large peak-to-peak ──
                median_ptp = np.median([np.ptp(wf[j * win_sz : (j + 1) * win_sz])
                                        for j in range(n_win)])
                if median_ptp > 0 and ptp > median_ptp * 2.0:
                    score += 0.12

                ch_scores.append(min(score, 1.0))

            # ── Inter-channel correlation (seizure = synchronized) ──
            corr_bonus = 0.0
            if len(ch_segments) >= 4:
                corrs = []
                for i in range(min(len(ch_segments), 8)):
                    for j in range(i + 1, min(len(ch_segments), 8)):
                        s1, s2 = ch_segments[i], ch_segments[j]
                        if len(s1) == len(s2) and len(s1) > 4:
                            c = np.corrcoef(s1, s2)[0, 1]
                            if not np.isnan(c):
                                corrs.append(abs(c))
                if corrs:
                    mean_corr = np.mean(corrs)
                    if mean_corr > 0.6:
                        corr_bonus = 0.15
                    elif mean_corr > 0.4:
                        corr_bonus = 0.08

            # Multi-channel consensus: seizure typically hits many channels
            n_ch = len(ch_scores)
            above_02 = sum(1 for s in ch_scores if s > 0.20)
            above_03 = sum(1 for s in ch_scores if s > 0.30)
            multi_ch_ratio = above_03 / max(n_ch, 1)
            spread_ratio = above_02 / max(n_ch, 1)

            # Window probability = weighted combo of mean score + multi-ch + correlation
            mean_score = np.mean(ch_scores) if ch_scores else 0
            win_prob = (0.35 * mean_score +
                        0.30 * multi_ch_ratio +
                        0.20 * spread_ratio +
                        0.15 * corr_bonus)
            # Scale up — raw scores are conservative
            win_prob = min(win_prob * 2.5, 0.99)

            win_probs.append(round(float(win_prob), 4))
            win_details.append({
                "window": w,
                "probability": round(float(win_prob), 4),
                "abnormal_channels": above_03,
                "mean_channel_score": round(float(mean_score), 4),
            })

        return win_probs, win_details

    # ── Result builder ─────────────────────────────────────────────
    def _build_result(self, waveforms, win_probs, win_details, n_ch, n_win):
        """Build a result dict matching the dashboard's expected format."""
        threshold = 0.35
        seizure_wins = [i for i, p in enumerate(win_probs) if p >= threshold]

        # Merge contiguous seizure windows into segments (±2 gap tolerance)
        segments = []
        if seizure_wins:
            start = seizure_wins[0]
            end = seizure_wins[0]
            for idx in seizure_wins[1:]:
                if idx - end <= 2:  # allow 2-window gap
                    end = idx
                else:
                    segments.append(self._seg_dict(start, end, n_win))
                    start = end = idx
            segments.append(self._seg_dict(start, end, n_win))

        has_seizure = len(segments) > 0
        max_prob = float(max(win_probs)) if win_probs else 0
        mean_prob = float(np.mean(win_probs)) if win_probs else 0

        return {
            "type": "result",
            "method": "image_analysis",
            "has_seizure": has_seizure,
            "confidence": round(max_prob, 4),
            "n_windows": n_win,
            "n_seizure_windows": len(seizure_wins),
            "n_channels_detected": n_ch,
            "max_prob": round(max_prob, 4),
            "mean_prob": round(mean_prob, 4),
            "threshold": threshold,
            "segments": segments,
            "n_segments": len(segments),
            "timeline": [round(float(p), 4) for p in win_probs],
            "window_details": win_details,
            "model": "Image Signal Analysis (OpenCV + adaptive scoring)",
        }

    @staticmethod
    def _seg_dict(start, end, n_win):
        return {
            "start": int(start),
            "end": int(end),
            "start_pct": round(start / n_win * 100, 1),
            "end_pct": round((end + 1) / n_win * 100, 1),
        }


# ── CLI quick-test ─────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, json

    if len(sys.argv) < 2:
        print("Usage: python image_analyzer.py <image_path>")
        sys.exit(1)

    analyzer = EEGImageAnalyzer()
    result = analyzer.analyze(sys.argv[1])
    print(json.dumps(result, indent=2))
