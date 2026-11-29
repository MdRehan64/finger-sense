import {
  FilesetResolver,
  HandLandmarker
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";

const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const HAND_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// MediaPipe HandLandmarker fingertip landmark indices:
// 4: Thumb tip, 8: Index tip, 12: Middle tip, 16: Ring tip, 20: Pinky tip
const FINGERTIP_INDICES = [4, 8, 12, 16, 20];

// Exponential moving average smoothing factor (0 < alpha <= 1).
// Lower = smoother, higher = more responsive.
const SMOOTHING_ALPHA = 0.45;

// Line visual styling: clean straight blue lines matching reference.
const LINE_COLOR = "#2589ff";
const LINE_GLOW = "rgba(37, 137, 255, 0.55)";
const LINE_WIDTH = 4.5;

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const videoEl = document.getElementById("webcam");
const canvasEl = document.getElementById("overlay");
const stageEl = document.getElementById("stage");
const placeholderEl = document.getElementById("placeholder");
const cameraStatusEl = document.getElementById("cameraStatus");
const handStatusEl = document.getElementById("handStatus");
const fpsCounterEl = document.getElementById("fpsCounter");
const errorBannerEl = document.getElementById("errorBanner");

const ctx = canvasEl.getContext("2d");

let handLandmarker = null;
let mediaStream = null;
let animationFrameId = null;
let isRunning = false;
let lastVideoTime = -1;
let lastDetectTimestamp = 0;

// Smoothed fingertip state for Left and Right hands
let smoothedHands = null;

// FPS tracking
let frameCount = 0;
let fpsLastTime = performance.now();

function setBadge(element, text, stateClass) {
  element.textContent = text;
  element.className = `status-badge ${stateClass}`;
}

function showError(message) {
  errorBannerEl.textContent = message;
  errorBannerEl.hidden = false;
}

function clearError() {
  errorBannerEl.textContent = "";
  errorBannerEl.hidden = true;
}

function clearCanvas() {
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
}

function resetTrackingState() {
  smoothedHands = null;
  clearCanvas();
}

function syncCanvasSize() {
  const vw = videoEl.videoWidth;
  const vh = videoEl.videoHeight;
  if (!vw || !vh) return;

  if (canvasEl.width !== vw || canvasEl.height !== vh) {
    canvasEl.width = vw;
    canvasEl.height = vh;
    stageEl.style.aspectRatio = `${vw} / ${vh}`;
  }
}

async function initHandLandmarker() {
  if (handLandmarker) return handLandmarker;

  setBadge(handStatusEl, "Loading AI model...", "status-warn");
  const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);

  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: HAND_MODEL_URL,
      delegate: "GPU"
    },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5
  });

  return handLandmarker;
}

/**
 * Separates detected hands into { left, right } using MediaPipe handedness.
 * Falls back to horizontal wrist order if MediaPipe assigns the same label
 * to both hands during extreme rotation, ensuring stable 1-to-1 pairing.
 */
function extractLeftAndRightHands(results) {
  const landmarksList = results?.landmarks;
  const handednessList = results?.handednesses;

  if (!landmarksList || landmarksList.length < 2) {
    return null;
  }

  let leftHand = null;
  let rightHand = null;

  for (let i = 0; i < 2; i++) {
    const label = handednessList?.[i]?.[0]?.categoryName;
    if (label === "Left" && !leftHand) {
      leftHand = landmarksList[i];
    } else if (label === "Right" && !rightHand) {
      rightHand = landmarksList[i];
    }
  }

  if (!leftHand || !rightHand) {
    const [first, second] = landmarksList;
    if (first[0].x <= second[0].x) {
      leftHand = first;
      rightHand = second;
    } else {
      leftHand = second;
      rightHand = first;
    }
  }

  return { left: leftHand, right: rightHand };
}

function extractFingertipPoints(handLandmarks, width, height) {
  return FINGERTIP_INDICES.map((index) => ({
    x: handLandmarks[index].x * width,
    y: handLandmarks[index].y * height
  }));
}

function smoothPoints(previousPoints, currentPoints) {
  if (!previousPoints) return currentPoints;

  return currentPoints.map((pt, idx) => ({
    x: previousPoints[idx].x + SMOOTHING_ALPHA * (pt.x - previousPoints[idx].x),
    y: previousPoints[idx].y + SMOOTHING_ALPHA * (pt.y - previousPoints[idx].y)
  }));
}

/**
 * Draws exactly five straight blue lines connecting corresponding fingertips
 * between the left and right hands. No circles, skeletons, or extra effects.
 */
function drawFiveBlueLines(leftTips, rightTips) {
  clearCanvas();

  ctx.save();
  ctx.strokeStyle = LINE_COLOR;
  ctx.lineWidth = LINE_WIDTH;
  ctx.lineCap = "round";
  ctx.shadowColor = LINE_GLOW;
  ctx.shadowBlur = 8;

  for (let i = 0; i < FINGERTIP_INDICES.length; i++) {
    ctx.beginPath();
    ctx.moveTo(leftTips[i].x, leftTips[i].y);
    ctx.lineTo(rightTips[i].x, rightTips[i].y);
    ctx.stroke();
  }

  ctx.restore();
}

function updateFps(now) {
  frameCount += 1;
  const elapsed = now - fpsLastTime;
  if (elapsed >= 500) {
    const fps = Math.round((frameCount * 1000) / elapsed);
    fpsCounterEl.textContent = String(fps);
    frameCount = 0;
    fpsLastTime = now;
  }
}

function renderLoop(now) {
  if (!isRunning) return;

  updateFps(now);

  if (videoEl.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
    syncCanvasSize();

    if (
      canvasEl.width > 0 &&
      canvasEl.height > 0 &&
      videoEl.currentTime !== lastVideoTime
    ) {
      lastVideoTime = videoEl.currentTime;
      const detectTimestamp = Math.max(now, lastDetectTimestamp + 0.01);
      lastDetectTimestamp = detectTimestamp;

      const results = handLandmarker.detectForVideo(videoEl, detectTimestamp);
      const detectedCount = results?.landmarks?.length ?? 0;
      const pairedHands = extractLeftAndRightHands(results);

      if (pairedHands) {
        const rawLeft = extractFingertipPoints(
          pairedHands.left,
          canvasEl.width,
          canvasEl.height
        );
        const rawRight = extractFingertipPoints(
          pairedHands.right,
          canvasEl.width,
          canvasEl.height
        );

        smoothedHands = {
          left: smoothPoints(smoothedHands?.left, rawLeft),
          right: smoothPoints(smoothedHands?.right, rawRight)
        };

        drawFiveBlueLines(smoothedHands.left, smoothedHands.right);
        setBadge(handStatusEl, "2 hands connected", "status-active");
      } else {
        resetTrackingState();
        if (detectedCount === 1) {
          setBadge(handStatusEl, "1 hand detected (need 2)", "status-warn");
        } else {
          setBadge(handStatusEl, "No hands detected", "status-idle");
        }
      }
    }
  }

  animationFrameId = requestAnimationFrame(renderLoop);
}

function formatCameraError(err) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    return "Webcam API is unavailable in this browser or requires a secure (HTTPS / localhost) context.";
  }

  switch (err?.name) {
    case "NotAllowedError":
    case "PermissionDeniedError":
      return "Camera permission was denied. Please allow webcam access in your browser settings and try again.";
    case "NotFoundError":
    case "DevicesNotFoundError":
      return "No webcam device was found on this system.";
    case "NotReadableError":
    case "TrackStartError":
      return "Your webcam is currently in use by another application.";
    default:
      return err?.message || "Failed to start camera or load hand tracking model.";
  }
}

async function startCamera() {
  if (isRunning) return;

  clearError();
  startBtn.disabled = true;
  setBadge(cameraStatusEl, "Starting...", "status-warn");

  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Webcam API is unavailable. Open this app on localhost or HTTPS.");
    }

    const [stream] = await Promise.all([
      navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 1280 },
          height: { ideal: 720 }
        },
        audio: false
      }),
      initHandLandmarker()
    ]);

    mediaStream = stream;
    videoEl.srcObject = mediaStream;
    await videoEl.play();

    syncCanvasSize();
    placeholderEl.classList.add("hidden");

    isRunning = true;
    lastVideoTime = -1;
    frameCount = 0;
    fpsLastTime = performance.now();

    stopBtn.disabled = false;
    setBadge(cameraStatusEl, "Active", "status-active");
    setBadge(handStatusEl, "Scanning for 2 hands...", "status-idle");

    animationFrameId = requestAnimationFrame(renderLoop);
  } catch (err) {
    stopCamera();
    const message = formatCameraError(err);
    showError(message);
    setBadge(cameraStatusEl, "Error", "status-error");
    setBadge(handStatusEl, "Stopped", "status-idle");
  }
}

function stopCamera() {
  isRunning = false;

  if (animationFrameId !== null) {
    cancelAnimationFrame(animationFrameId);
    animationFrameId = null;
  }

  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop());
    mediaStream = null;
  }

  videoEl.srcObject = null;
  lastVideoTime = -1;
  resetTrackingState();

  placeholderEl.classList.remove("hidden");
  startBtn.disabled = false;
  stopBtn.disabled = true;
  fpsCounterEl.textContent = "0";
  setBadge(cameraStatusEl, "Offline", "status-idle");
  setBadge(handStatusEl, "Waiting for camera", "status-idle");
}

startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);
window.addEventListener("beforeunload", stopCamera);
