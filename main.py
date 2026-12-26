"""
Motion Trace Handwriting
------------------------
A small, honest computer-vision pipeline that reconstructs handwriting from
the *motion* of a pen tip. No LLM is involved:

    webcam -> HSV colour tracking of the pen tip -> stroke segmentation
           -> motion trace -> template matching -> inferred text

Run it:
    python main.py              # webcam mode
    python main.py --camera 1   # if you have more than one camera
    python main.py --demo       # synthetic preview video + screenshot (no camera)
    python main.py --selftest   # check the letter recogniser

Controls (webcam mode):
    Click the pen tip in the left panel   calibrate its colour
    SPACE   start / pause writing
    R       start / stop recording an .mp4 demo
    C       clear everything
    BACKSPACE  delete the last letter
    S       save a screenshot (.png)
    Q       quit

Tips for a clean demo:
    * An ordinary blue ballpoint pen works as-is: keep its blue cap on the
      back end, facing the camera, and click the blue part to calibrate.
    * Write BIG, in the air (no notebook), inside the dashed guide box,
      one letter at a time, close to the camera.
    * Pause about a second between letters: the letter is saved by itself
      when the pen stays still, then move to where the next letter starts.
    * Supported one-stroke letters: c e l m n o r s u v w x z
      Try: wow / move / come / sun / love
"""

import argparse
import math
import time
from datetime import datetime

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Layout (square 1080x1080, good for a LinkedIn video)
# --------------------------------------------------------------------------
W = H = 1080
HEADER_H = 56
PANEL_W = W // 2          # 540
PANEL_H = 350
TRACE_TITLE_H = 48
TRACE_H = 440
# inferred-text area takes the rest: 1080 - 56 - 350 - 48 - 440 = 186

# Writing guide box inside the camera panel, as fractions of the panel.
GUIDE = (0.10, 0.14, 0.90, 0.90)   # x0, y0, x1, y1


def bgr(hex_color):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


BG = bgr("#06222e")
BG_TRACE = bgr("#072a38")
CREAM = bgr("#f7f3e8")
TEAL = bgr("#2dd4bf")
ORANGE = bgr("#f59e0b")
WHITE = (255, 255, 255)
GREY = bgr("#9fb6bf")
DARK_TEXT = bgr("#12303d")
DOT = bgr("#14505f")

FONT = cv2.FONT_HERSHEY_SIMPLEX


# --------------------------------------------------------------------------
# Letter templates: one polyline per letter, in a unit box (y grows downward)
# --------------------------------------------------------------------------
def _arc(cx, cy, rx, ry, start_deg, end_deg, n=28):
    return [
        (cx + rx * math.cos(math.radians(a)), cy + ry * math.sin(math.radians(a)))
        for a in np.linspace(start_deg, end_deg, n)
    ]


TEMPLATES = {
    "c": _arc(0.52, 0.50, 0.36, 0.42, -55, 235),
    "e": [(0.18, 0.50), (0.82, 0.44), (0.80, 0.22), (0.48, 0.08),
          (0.22, 0.26), (0.18, 0.60), (0.44, 0.88), (0.80, 0.80)],
    "l": [(0.55, 0.06), (0.42, 0.55), (0.38, 0.88), (0.62, 0.92)],
    "m": [(0.12, 0.92), (0.12, 0.14), (0.28, 0.34), (0.48, 0.16),
          (0.52, 0.92), (0.52, 0.34), (0.70, 0.16), (0.88, 0.36), (0.88, 0.92)],
    "n": [(0.18, 0.92), (0.18, 0.14), (0.34, 0.34), (0.62, 0.16),
          (0.82, 0.38), (0.82, 0.92)],
    "o": _arc(0.50, 0.50, 0.36, 0.42, -90, 262),
    "r": [(0.24, 0.92), (0.24, 0.14), (0.26, 0.38), (0.52, 0.18), (0.80, 0.34)],
    "s": [(0.78, 0.20), (0.50, 0.06), (0.24, 0.22), (0.26, 0.44),
          (0.55, 0.56), (0.78, 0.68), (0.72, 0.88), (0.42, 0.96), (0.18, 0.82)],
    "u": [(0.18, 0.10), (0.20, 0.68), (0.42, 0.92), (0.70, 0.86),
          (0.82, 0.60), (0.82, 0.10), (0.82, 0.92)],
    "v": [(0.12, 0.10), (0.50, 0.92), (0.88, 0.10)],
    "w": [(0.06, 0.10), (0.26, 0.92), (0.50, 0.30), (0.74, 0.92), (0.94, 0.10)],
    "x": [(0.14, 0.10), (0.86, 0.90), (0.86, 0.10), (0.14, 0.90)],
    "z": [(0.14, 0.12), (0.86, 0.12), (0.14, 0.88), (0.86, 0.88)],
}


# --------------------------------------------------------------------------
# Recogniser: resample the stroke, normalise it, compare with the templates
# --------------------------------------------------------------------------
def resample(points, n=64):
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return np.repeat(pts, n, axis=0) if len(pts) else np.zeros((n, 2))
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = seg.sum()
    if total < 1e-9:
        return np.repeat(pts[:1], n, axis=0)
    dist = np.concatenate([[0], np.cumsum(seg)])
    targets = np.linspace(0, total, n)
    return np.column_stack([np.interp(targets, dist, pts[:, 0]),
                            np.interp(targets, dist, pts[:, 1])])


def normalise(points):
    pts = resample(points)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    size = np.maximum(hi - lo, 1e-6)
    pts = (pts - (lo + hi) / 2) / size.max()
    aspect = float(size[0] / size[1])
    return pts, aspect


_TEMPLATE_CACHE = {ch: normalise(pts) for ch, pts in TEMPLATES.items()}


def recognise(points):
    """Return (letter, confidence 0..1). One stroke in, one letter out."""
    if len(points) < 8:
        return "?", 0.0
    pts, aspect = normalise(points)
    scored = []
    for ch, (tpl, tpl_aspect) in _TEMPLATE_CACHE.items():
        dist = float(np.mean(np.linalg.norm(pts - tpl, axis=1)))
        aspect_penalty = 0.06 * abs(math.log(max(aspect, 0.05) / max(tpl_aspect, 0.05)))
        scored.append((dist + aspect_penalty, ch))
    scored.sort()
    best_score, best = scored[0]
    confidence = float(math.exp(-best_score * 4.5))
    if confidence < 0.18:
        return "?", confidence
    return best, confidence


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------
def centred_text(img, text, cx, cy, scale, colour, thickness=2):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thickness)
    cv2.putText(img, text, (int(cx - tw / 2), int(cy + th / 2)),
                FONT, scale, colour, thickness, cv2.LINE_AA)


def dashed_rect(img, p0, p1, colour, dash=14, gap=10, thickness=2):
    x0, y0 = p0
    x1, y1 = p1
    for x in range(x0, x1, dash + gap):
        cv2.line(img, (x, y0), (min(x + dash, x1), y0), colour, thickness)
        cv2.line(img, (x, y1), (min(x + dash, x1), y1), colour, thickness)
    for y in range(y0, y1, dash + gap):
        cv2.line(img, (x0, y), (x0, min(y + dash, y1)), colour, thickness)
        cv2.line(img, (x1, y), (x1, min(y + dash, y1)), colour, thickness)


def guide_box():
    return (int(GUIDE[0] * PANEL_W), int(GUIDE[1] * PANEL_H),
            int(GUIDE[2] * PANEL_W), int(GUIDE[3] * PANEL_H))


def norm_width():
    """Width of the guide box in units of its height (keeps x/y to one scale,
    so a round letter stays round for the recogniser)."""
    gx0, gy0, gx1, gy1 = guide_box()
    return (gx1 - gx0) / (gy1 - gy0)


def panel_to_norm(px, py):
    """Panel pixel -> writing-region coordinates (y is 0..1 inside the guide)."""
    gx0, gy0, gx1, gy1 = guide_box()
    return ((px - gx0) / (gy1 - gy0), (py - gy0) / (gy1 - gy0))


def norm_to_trace(nx, ny, trace_top):
    # A single scale for both axes, centred: the trace keeps the shape of
    # the real movement instead of stretching it sideways.
    pad_x, pad_y = 60, 34
    scale = min((W - 2 * pad_x) / norm_width(), TRACE_H - 2 * pad_y)
    x0 = (W - norm_width() * scale) / 2
    y0 = trace_top + (TRACE_H - scale) / 2
    return int(round(x0 + nx * scale)), int(round(y0 + ny * scale))


def flatten(stroke):
    return [p for segment in stroke for p in segment]


def render(original, tip, strokes, current, inferred, status, recording=False):
    """Compose the full 1080x1080 frame. `tip` is a panel pixel or None."""
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:] = BG

    # --- headers -----------------------------------------------------------
    centred_text(canvas, "Original", PANEL_W // 2, HEADER_H // 2, 0.95, WHITE, 2)
    centred_text(canvas, "Tracking", PANEL_W + PANEL_W // 2, HEADER_H // 2, 0.95, WHITE, 2)
    cv2.line(canvas, (PANEL_W, 8), (PANEL_W, HEADER_H - 8), DOT, 2)
    if recording:
        cv2.circle(canvas, (W - 118, HEADER_H // 2), 9, (60, 60, 230), -1)
        cv2.putText(canvas, "REC", (W - 100, HEADER_H // 2 + 7),
                    FONT, 0.7, WHITE, 2, cv2.LINE_AA)

    # --- camera panels -----------------------------------------------------
    panel = cv2.resize(original, (PANEL_W, PANEL_H))
    gx0, gy0, gx1, gy1 = guide_box()
    dashed_rect(panel, (gx0, gy0), (gx1, gy1), TEAL, thickness=2)
    canvas[HEADER_H:HEADER_H + PANEL_H, 0:PANEL_W] = panel

    tracking = panel.copy()
    trail = flatten(current)[-40:] if current else []
    for i in range(1, len(trail)):
        def to_px(p):
            return (int(gx0 + p[0] * (gy1 - gy0)), int(gy0 + p[1] * (gy1 - gy0)))
        cv2.line(tracking, to_px(trail[i - 1]), to_px(trail[i]), TEAL, 3, cv2.LINE_AA)
    if tip is not None:
        cv2.circle(tracking, tip, 26, ORANGE, 4, cv2.LINE_AA)
        cv2.circle(tracking, tip, 13, TEAL, 3, cv2.LINE_AA)
        cv2.circle(tracking, tip, 4, ORANGE, -1, cv2.LINE_AA)
    canvas[HEADER_H:HEADER_H + PANEL_H, PANEL_W:W] = tracking

    # --- motion trace ------------------------------------------------------
    trace_title_top = HEADER_H + PANEL_H
    centred_text(canvas, "Motion trace", W // 2,
                 trace_title_top + TRACE_TITLE_H // 2, 0.95, WHITE, 2)
    trace_top = trace_title_top + TRACE_TITLE_H
    canvas[trace_top:trace_top + TRACE_H, :] = BG_TRACE
    for gx in range(40, W - 20, 36):
        for gy in range(trace_top + 24, trace_top + TRACE_H - 14, 36):
            cv2.circle(canvas, (gx, gy), 2, DOT, -1)

    all_strokes = list(strokes) + ([current] if current and flatten(current) else [])
    for stroke in all_strokes:
        for segment in stroke:
            pts = [norm_to_trace(x, y, trace_top) for x, y in segment]
            for i in range(1, len(pts)):
                cv2.line(canvas, pts[i - 1], pts[i], TEAL, 5, cv2.LINE_AA)
        flat = flatten(stroke)
        if flat:
            cv2.circle(canvas, norm_to_trace(*flat[0], trace_top), 7, ORANGE, -1,
                       cv2.LINE_AA)
    if tip is not None and current and flatten(current):
        last = flatten(current)[-1]
        cv2.circle(canvas, norm_to_trace(*last, trace_top), 10, TEAL, 3, cv2.LINE_AA)

    # --- inferred text -----------------------------------------------------
    inf_top = trace_top + TRACE_H
    canvas[inf_top:H, :] = CREAM
    centred_text(canvas, "Inferred text", W // 2, inf_top + 34, 0.85, DARK_TEXT, 2)
    preview = ""
    if current and len(flatten(current)) >= 8:
        ch, _ = recognise(flatten(current))
        preview = ch
    shown = inferred + (f"  ({preview})" if preview else "")
    centred_text(canvas, shown if shown else "...", W // 2, inf_top + 104,
                 1.9, DARK_TEXT, 4)
    centred_text(canvas, status, W // 2, H - 22, 0.55, bgr("#5b7480"), 1)
    return canvas


# --------------------------------------------------------------------------
# Pen-tip tracking by colour
# --------------------------------------------------------------------------
class TipTracker:
    def __init__(self):
        # Default: the blue cap of an ordinary blue ballpoint pen (e.g. Roto).
        # Blue is far from skin colour, so the face can never be mistaken
        # for the pen. Click the blue part to calibrate it exactly.
        self.lower = np.array([92, 90, 50])
        self.upper = np.array([112, 255, 255])
        self.smooth = None

    def calibrate(self, frame_bgr, px, py):
        """Sample the colour at (px, py) in a panel-sized frame."""
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        x0, x1 = max(0, px - 6), min(hsv.shape[1], px + 7)
        y0, y1 = max(0, py - 6), min(hsv.shape[0], py + 7)
        patch = hsv[y0:y1, x0:x1].reshape(-1, 3)
        h, s, v = np.median(patch, axis=0)
        self.lower = np.array([max(0, h - 10), max(90, s - 60), max(70, v - 70)])
        self.upper = np.array([min(179, h + 10), 255, 255])
        self.smooth = None
        return int(h), int(s), int(v)

    def find(self, frame_bgr):
        """Return the smoothed tip position (panel pixels) or None."""
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower, self.upper)
        # Red hues wrap around 0/179 in OpenCV HSV.
        if self.lower[0] <= 2:
            mask |= cv2.inRange(hsv, np.array([168, self.lower[1], self.lower[2]]),
                                np.array([179, 255, 255]))
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        # A pen tip is a small, fairly round blob. Reject big regions (a face,
        # a hand, a wall) so skin can never win over the marker.
        gx0, gy0, gx1, gy1 = guide_box()
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 60 <= area <= 8000:
                continue
            bx, by, bw, bh = cv2.boundingRect(contour)
            # Ruled notebook lines are long and thin; a pen cap is not.
            if bw < 8 or bh < 8 or not 0.22 <= bw / bh <= 4.5:
                continue
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * math.pi * area / max(perimeter * perimeter, 1e-6)
            if circularity < 0.16:  # a pen cap is elongated
                continue
            (cx, cy), _r = cv2.minEnclosingCircle(contour)
            # Only track inside the dashed guide box. Anything outside it
            # (notebook, clothes, background) is ignored completely.
            if not (gx0 - 10 <= cx <= gx1 + 10 and gy0 - 10 <= cy <= gy1 + 10):
                continue
            distance = 0.0
            if self.smooth is not None:
                distance = float(np.linalg.norm(
                    np.array([cx, cy]) - self.smooth))
            # Prefer round blobs near where the tip was last seen.
            candidates.append((distance - 250 * circularity, cx, cy))
        if not candidates:
            return None
        candidates.sort()
        _score, cx, cy = candidates[0]
        point = np.array([cx, cy], dtype=np.float64)
        if self.smooth is None or np.linalg.norm(point - self.smooth) > 220:
            self.smooth = point
        else:
            self.smooth = 0.35 * point + 0.65 * self.smooth
        return int(self.smooth[0]), int(self.smooth[1])


class LetterPacer:
    """Saves a letter when the pen pauses, so letters stay separate.

    Before this, a letter only ended when the tip disappeared from the
    camera, so pausing with the pen still visible glued the next letter
    onto the previous one. Now: hold the pen still for `dwell` seconds
    and the letter is finished; it stays on hold (adding nothing) until
    the pen moves to where the next letter starts.
    """

    def __init__(self, dwell=0.9, move_eps=0.035, release_dist=0.07):
        self.dwell = dwell
        self.move_eps = move_eps
        self.release_dist = release_dist
        self.reset()

    def reset(self):
        self.anchor = None
        self.anchor_since = 0.0
        self.hold = None

    def gate(self, point):
        """False while on hold near the finished letter, so a still pen
        does not immediately start a new stroke."""
        if self.hold is None:
            return True
        if math.hypot(point[0] - self.hold[0],
                      point[1] - self.hold[1]) < self.release_dist:
            return False
        self.hold = None
        self.anchor = None
        return True

    def observe(self, point, now, stroke_ready):
        """True exactly once, when the pen has been still long enough
        after a real stroke that the letter should be finished."""
        if self.hold is not None:
            return False
        if self.anchor is None or math.hypot(
                point[0] - self.anchor[0],
                point[1] - self.anchor[1]) > self.move_eps:
            self.anchor = point
            self.anchor_since = now
            return False
        if stroke_ready and now - self.anchor_since >= self.dwell:
            self.hold = point
            self.anchor = None
            return True
        return False


def crop_to_panel(frame):
    """Centre-crop a camera frame to the panel aspect ratio, mirrored."""
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    target = PANEL_W / PANEL_H
    if w / h > target:
        new_w = int(h * target)
        x0 = (w - new_w) // 2
        frame = frame[:, x0:x0 + new_w]
    else:
        new_h = int(w / target)
        y0 = (h - new_h) // 2
        frame = frame[y0:y0 + new_h, :]
    return cv2.resize(frame, (PANEL_W, PANEL_H))


# --------------------------------------------------------------------------
# Webcam mode
# --------------------------------------------------------------------------
def run_camera(camera_index):
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print("Could not open the camera. Close other apps using it, "
              "or try:  python main.py --camera 1")
        return

    tracker = TipTracker()
    strokes, current = [], []
    inferred, confidences = "", []
    writing = False
    last_seen = 0.0
    pending_jump = [None, 0]   # candidate point + how often it repeated
    pacer = LetterPacer()
    status = "v4 - Pen close, in the air, INSIDE the box, click its blue part"
    writer = None
    latest_panel = [None]          # shared with the mouse callback
    click = [None]

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and HEADER_H <= y < HEADER_H + PANEL_H:
            click[0] = (x % PANEL_W, y - HEADER_H)

    cv2.namedWindow("Motion Trace Handwriting", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Motion Trace Handwriting", 900, 900)
    cv2.setMouseCallback("Motion Trace Handwriting", on_mouse)

    def finish_stroke():
        nonlocal current, inferred
        flat = flatten(current)
        if len(flat) >= 8:
            ch, conf = recognise(flat)
            strokes.append(current)
            inferred += ch
            confidences.append(conf)
        current = []

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame could not be read.")
            break
        panel = crop_to_panel(frame)
        latest_panel[0] = panel

        if click[0] is not None:
            px, py = click[0]
            h, s, v = tracker.calibrate(panel, px, py)
            status = f"Calibrated on the tip colour (H={h} S={s} V={v}) - press SPACE"
            click[0] = None

        tip = tracker.find(panel)
        now = time.time()
        if tip is not None:
            last_seen = now
            if writing:
                point = panel_to_norm(*tip)
                if not pacer.gate(point):
                    pass        # on hold after a saved letter: add nothing
                elif not current:
                    current = [[point]]
                    pending_jump = [None, 0]
                else:
                    last = current[-1][-1]
                    jump = math.hypot(point[0] - last[0], point[1] - last[1])
                    if jump > 0.16:
                        # A sudden teleport is usually tracking noise. Only
                        # accept it if it stays there for a few frames, and
                        # then as a new segment, never as a drawn line.
                        if pending_jump[0] is not None and math.hypot(
                                point[0] - pending_jump[0][0],
                                point[1] - pending_jump[0][1]) < 0.05:
                            pending_jump[1] += 1
                        else:
                            pending_jump = [point, 1]
                        if pending_jump[1] >= 4:
                            current.append([point])
                            pending_jump = [None, 0]
                    elif jump > 0.008:
                        current[-1].append(point)
                        pending_jump = [None, 0]
                # Pausing with the pen still visible also ends the letter.
                flat = flatten(current)
                extent = 0.0
                if len(flat) >= 8:
                    xs = [p[0] for p in flat]
                    ys = [p[1] for p in flat]
                    extent = max(max(xs) - min(xs), max(ys) - min(ys))
                if pacer.observe(point, now, extent > 0.15):
                    finish_stroke()
                    status = "Letter saved - move the pen to the next letter"
        elif writing and current and now - last_seen > 0.65:
            finish_stroke()                     # tip hidden ~0.65s = letter done
            pacer.reset()
            status = "Letter saved - bring the pen back for the next letter"

        conf_text = ""
        if confidences:
            conf_text = f"   avg confidence {np.mean(confidences) * 100:.0f}%"
        canvas = render(panel, tip, strokes, current, inferred,
                        status + conf_text, recording=writer is not None)
        if writer is not None:
            writer.write(canvas)
        cv2.imshow("Motion Trace Handwriting", canvas)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            writing = not writing
            pacer.reset()
            if not writing:
                finish_stroke()
            status = "Writing... hold still 1s to save each letter" if writing else \
                "Paused - SPACE to write again"
        elif key == ord("c"):
            strokes, current, inferred, confidences = [], [], "", []
            pacer.reset()
            status = "Cleared - press SPACE and write"
        elif key == 8:                          # backspace
            if strokes:
                strokes.pop()
                inferred = inferred[:-1]
                if confidences:
                    confidences.pop()
        elif key == ord("s"):
            name = f"motion_trace_{datetime.now():%Y%m%d_%H%M%S}.png"
            cv2.imwrite(name, canvas)
            status = f"Saved {name}"
            print("Saved", name)
        elif key == ord("r"):
            if writer is None:
                name = f"motion_demo_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                writer = cv2.VideoWriter(
                    name, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
                status = f"Recording {name} - R again to stop"
                print("Recording", name)
            else:
                writer.release()
                writer = None
                status = "Recording saved"

    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()


# --------------------------------------------------------------------------
# Synthetic demo (preview only - clearly not a real camera recording)
# --------------------------------------------------------------------------
def _letter_path(letter, box):
    x0, y0, x1, y1 = box
    pts = [(x0 + x * (x1 - x0), y0 + y * (y1 - y0)) for x, y in TEMPLATES[letter]]
    return [tuple(p) for p in resample(pts, 90)]


def _synthetic_panel(tip_px):
    panel = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
    for row in range(PANEL_H):                      # soft paper gradient
        shade = int(232 - 26 * row / PANEL_H)
        panel[row, :] = (shade - 12, shade - 4, shade)
    for y in range(60, PANEL_H, 56):                # ruled lines
        cv2.line(panel, (0, y), (PANEL_W, y), (205, 198, 182), 1)
    if tip_px is not None:
        tx, ty = tip_px
        # pen body: a white barrel going up-right from the tip, with shadow
        end = (tx + 150, ty - 190)
        cv2.line(panel, (tx + 14, ty + 12), (end[0] + 14, end[1] + 12),
                 (196, 190, 178), 34, cv2.LINE_AA)
        cv2.line(panel, (tx, ty), end, (248, 248, 246), 30, cv2.LINE_AA)
        cv2.line(panel, (tx, ty), (tx + 34, ty - 44), bgr("#334155"), 16, cv2.LINE_AA)
        cv2.circle(panel, (tx, ty), 13, ORANGE, -1, cv2.LINE_AA)
    return panel


def run_demo(word="wow"):
    fps = 30
    boxes = [(0.04, 0.18, 0.52, 0.82), (0.57, 0.18, 0.94, 0.82),
             (0.99, 0.18, 1.47, 0.82)][:len(word)]
    paths = [_letter_path(ch, box) for ch, box in zip(word, boxes)]
    letter_frames, pause_frames, hold_frames = 42, 14, 36

    writer = cv2.VideoWriter("demo-preview.mp4",
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    strokes, inferred = [], ""
    status = "Synthetic preview - run python main.py for the real camera demo"
    last_canvas = None

    def emit(tip_norm, current):
        nonlocal last_canvas
        if tip_norm is None:
            panel, tip_px = _synthetic_panel(None), None
        else:
            gx0, gy0, gx1, gy1 = guide_box()
            tip_px = (int(gx0 + tip_norm[0] * (gy1 - gy0)),
                      int(gy0 + tip_norm[1] * (gy1 - gy0)))
            panel = _synthetic_panel(tip_px)
        last_canvas = render(panel, tip_px, strokes, current, inferred, status)
        writer.write(last_canvas)

    for _ in range(15):
        emit(paths[0][0], [])
    for path in paths:
        current = [[]]
        for i in range(letter_frames):
            upto = max(2, int(len(path) * (i + 1) / letter_frames))
            current = [path[:upto]]
            emit(path[upto - 1], current)
        ch, conf = recognise(path)
        strokes.append([path])
        inferred += ch
        print(f"letter -> {ch}  (confidence {conf * 100:.0f}%)")
        for _ in range(pause_frames):
            emit(path[-1], [])
    for _ in range(hold_frames):
        emit(paths[-1][-1], [])

    writer.release()
    cv2.imwrite("preview.png", last_canvas)
    print(f"Demo word '{word}' inferred as '{inferred}'")
    print("Wrote demo-preview.mp4 and preview.png")


def run_selftest():
    rng = np.random.default_rng(7)
    ok = True
    for ch, tpl in TEMPLATES.items():
        pts = np.asarray(tpl, dtype=np.float64)
        pts = pts * np.array([0.82, 1.0]) + rng.normal(0, 0.02, pts.shape)
        got, conf = recognise([tuple(p) for p in resample(pts, 90)])
        mark = "OK " if got == ch else "MISS"
        ok &= got == ch
        print(f"{mark}  wrote '{ch}' -> read '{got}'  ({conf * 100:.0f}%)")
    print("All letters recognised." if ok else "Some letters missed - see above.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Motion Trace Handwriting")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--demo", action="store_true",
                        help="write a synthetic preview video + screenshot")
    parser.add_argument("--selftest", action="store_true",
                        help="test the letter recogniser")
    args = parser.parse_args()
    if args.selftest:
        run_selftest()
    elif args.demo:
        run_demo()
    else:
        run_camera(args.camera)
