# Lip reading helper (experimental, Mac)

Reads lips from the video only (no sound) with [Auto-AVSR](https://github.com/mpc001/auto_avsr) and sends the words to the web app as subtitles.

**How well it works:** the model gets about 1 word in 5 wrong on clear, front-facing TV footage, and many more in a normal room. English only. Face the camera, light your mouth well, keep within about 1 m, and speak short sentences. Each sentence appears a few seconds after you stop talking.

## Start it
1. Download this repo: https://github.com/SolidVisualisation/webcam-recognition/archive/refs/heads/main.zip, unzip it.
2. Open Terminal, then:
   ```
   cd ~/Downloads/webcam-recognition-main/lipread
   chmod +x run.sh
   ./run.sh --list          # see which number your camera is
   ./run.sh --camera 0      # start (first run downloads about 2.5 GB, 10 to 20 minutes)
   ```
   macOS will ask to let Terminal use the camera: allow it.
3. In the web app, tick **Lip reading**. Chrome may ask to let the page reach apps on this device: allow it. The label next to the tickbox shows `ready`, `watching lips` or `reading…`.

Stop it with Ctrl+C. Options: `--sensitivity 0.004` (react to smaller mouth movements), `--device mps` (try the Mac GPU), `--file clip.mp4` (lip-read a video file).

## How it works
MediaPipe finds the face and mouth 25 times a second. When the mouth keeps moving, the helper records until it has been still for 0.8 s (at most 6 s), aligns and crops the mouth like the model's training data, and runs Auto-AVSR on that clip. Results go to `http://localhost:8787/events` for the web app. Nothing leaves the Mac.

Model licence: code Apache 2.0; the pre-trained weights come with the training datasets' terms (research use).
