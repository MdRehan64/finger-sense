# AI Finger Connection System

A real-time webcam-based computer vision web application built with **MediaPipe Tasks Vision (`HandLandmarker`)**, **HTML5 Canvas**, and **WebRTC (`getUserMedia`)**.

When both hands are visible to the webcam, the application tracks all five fingertips on each hand and draws **exactly five straight blue lines** connecting corresponding fingertips:

- Left Thumb → Right Thumb
- Left Index → Right Index
- Left Middle → Right Middle
- Left Ring → Right Ring
- Left Pinky → Right Pinky

If either hand leaves the frame, all connecting lines are removed immediately.

## Project Structure

- `index.html` — Application layout, controls, status indicators, video & canvas stage
- `style.css` — Responsive dark-themed styling for desktop and mobile
- `script.js` — MediaPipe `HandLandmarker` initialization, webcam lifecycle, coordinate smoothing, and 5-line Canvas rendering
- `README.md` — Setup and usage instructions

## Running Locally

Browsers require a secure context (`localhost` or `https://`) for `navigator.mediaDevices.getUserMedia`. Serve the project folder over a local HTTP server:

```bash
python -m http.server 8000
```

Then open [http://localhost:8000](http://localhost:8000) in a modern browser (Chrome, Edge, Firefox, or Safari).

## Usage

1. Click **START CAMERA** and grant webcam permission when prompted.
2. Hold both hands in front of the camera facing each other.
3. Move your hands closer, farther apart, or move individual fingers — the five blue connecting lines follow in real time.
4. Click **STOP CAMERA** to release all webcam tracks and stop tracking.
