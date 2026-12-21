# Webcam object recognition (step 1)

Live object detection and tracking from your webcam, running fully in the browser.

## Run it
1. Download `index.html` (it is self-contained).
2. Double-click `index.html` to open it in Chrome, Edge or Firefox, then press **Start camera** and allow camera access.
   - If your browser blocks the camera on a local file, run `python3 -m http.server 8000` inside the folder and open http://localhost:8000
3. An internet connection is needed the first time to load the recognition library and model.

## What it does
- Detects the 80 COCO object types (person, cup, phone, laptop, chair, bottle, cat, dog…) with TensorFlow.js COCO-SSD.
- Gives each object a number that stays with it while it is in view, even through brief dropouts.
- Marks each object Moving (solid box, trail) or Still (dashed box), measured over ~0.7 s so box jitter doesn't count as motion.
- Lists what is in view now and logs when objects appear and leave.
- Controls: camera picker, Fast/Accurate model, confidence threshold, trails, mirror, pause.

## Tests
`node tests/tracker.test.js` checks the tracker (it reads it from index.html) (stable ids, dropouts, two objects of the same type, false positives, still vs moving).

## Next steps
- Face detection and recognition: spot new faces, ask for a name, store face descriptors locally (IndexedDB).
- Greeting known people when the app starts.
