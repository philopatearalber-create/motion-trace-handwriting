# Motion Trace Handwriting

Write letters in the air in front of your webcam. Motion Trace Handwriting
tracks the blue cap of an ordinary pen, draws the motion trace of each letter,
segments letters by a short pause, and infers the letter with template
matching. It is a small, explicit computer-vision pipeline — not an LLM.

![Preview](preview.png)

## Pipeline

```
Webcam -> HSV colour tracking of the pen cap -> letter segmentation
       -> motion-trace rendering -> template matching -> inferred letter
```

## Run it

Windows: double-click `START-HERE.bat` (installs what it needs on first run).

Any OS:

```bash
pip install -r requirements.txt
python main.py
```

1. Keep the blue cap on the end of an ordinary blue pen, visible to the camera.
2. Click the blue part of the pen in the **Original** panel to calibrate its
   exact shade. A circle in the **Tracking** panel means tracking works.
3. Press **SPACE** to start writing. Write big, one letter at a time, inside
   the dashed box. Hold the pen still for about a second after each letter —
   it saves automatically ("Letter saved"), then move to the next letter.
4. Press **R** to record a square 1080×1080 demo video, **S** for a PNG
   snapshot, **C** to clear, **Backspace** to delete the last letter,
   **Q** to quit.

No camera handy? `python main.py --demo` renders a synthetic preview, and
`python main.py --selftest` checks letter recognition.

## Supported letters

One-stroke letters written without lifting the pen:

```
c  e  l  m  n  o  r  s  u  v  w  x  z
```

Good words to try: `wow`, `move`, `come`, `sun`, `love`.

## Honest limits

- Recognises separate one-stroke letters, not connected handwriting or full
  sentences.
- Needs a coloured marker on the pen tip for stable tracking.
- Does not use pen sound yet. Next step: a small sequence model (PyTorch)
  trained on motion traces, plus audio features.

## Built with

Python, OpenCV, NumPy. Built in December 2026; AI tools helped write and
debug code.
