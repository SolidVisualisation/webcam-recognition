# Webcam recognition

Live link: https://solidvisualisation.github.io/webcam-recognition/

Runs entirely in the browser. Video never leaves the device; only optional phone alerts are sent (to ntfy.sh).

## Features
- **Objects**: pick the model under the video; the active one is named below it.
  - YOLOE-11S open vocabulary (default): about 1,250 types (LVIS list plus household items such as robot vacuum, ukulele, Mac mini, vase). Knows the most, guesses wrong more often.
  - YOLOv8S / YOLOv8N trained on Open Images V7: 600 types, steadier.
- **Tracking**: each object keeps a number while in view, and is marked Moving or Still.
- **Faces**: a new face is asked for a name; known people are greeted (on screen and spoken). Faces are stored only in this browser (localStorage). Manage them under "People I know".
- **Subtitles**: uses the microphone and the browser's speech recognition. Mouth movement from face landmarks shows *who* is speaking. This is not lip reading.
- **Lip reading (experimental)**: a helper on the Mac reads lips from video only and sends subtitles to the app. See `lipread/README.md`.
- **Surveillance**: tick it under the video. Unknown faces raise a silent on-screen "Unknown person detected" alarm. Optional phone/email alerts with a photo through the free ntfy app.
- **Camera**: requests the full 4:3 sensor and the widest zoom; mirror is off by default except for front cameras and is remembered per camera.

## Files
- `index.html`: page and tracker (between TRACKER START/END)
- `app.js`: camera, detectors, faces, subtitles, surveillance
- `models/`: ONNX object models and their class lists (exported from Ultralytics weights)

## Tests
`node tests/tracker.test.js`
