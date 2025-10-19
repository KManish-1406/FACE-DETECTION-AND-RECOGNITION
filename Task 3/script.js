// ======== Configuration ========
const USE_LOCAL_MODELS = false; // set true if you downloaded models/ locally
const MODEL_PATH = USE_LOCAL_MODELS
  ? "./models"
  : "https://justadudewhohacks.github.io/face-api.js/models";

// FaceMatcher distance threshold: lower = stricter
const MATCH_THRESHOLD = 0.45;

// ======== Elements ========
const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const statusBox = document.getElementById("status");

const startBtn = document.getElementById("startCam");
const stopBtn = document.getElementById("stopCam");
const clearBtn = document.getElementById("clearOverlays");
const recogOnBtn = document.getElementById("recognizeOn");
const recogOffBtn = document.getElementById("recognizeOff");
const captureBtn = document.getElementById("capture");
const nameInput = document.getElementById("personName");
const imageInput = document.getElementById("imageInput");
const peopleList = document.getElementById("people");
const exportBtn = document.getElementById("exportDataset");
const importInput = document.getElementById("importDataset");
const resetBtn = document.getElementById("resetDataset");

// ======== State ========
let stream = null;
let recognizing = false;
let detectorOptions = new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.5 });
let labeled = [];                 // [{ label, descriptors: [Float32Array,…] }]
let matcher = null;               // faceapi.FaceMatcher
const LS_KEY = "faceweb.dataset.v1";

const ctx = overlay.getContext("2d");

// ======== Boot ========
window.addEventListener("DOMContentLoaded", async () => {
  status("Loading models…");
  await Promise.all([
    faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_PATH),
    faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_PATH),
    faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_PATH),
  ]);

  status("Models ready. Start the camera or open an image.");
  loadDatasetFromLocalStorage();
  resizeCanvasToVideo();

  bindUI();
});

// ======== UI Handlers ========
function bindUI() {
  startBtn.onclick = startCamera;
  stopBtn.onclick = stopCamera;
  clearBtn.onclick = () => ctx.clearRect(0, 0, overlay.width, overlay.height);

  recogOnBtn.onclick = () => { recognizing = true; loop(); status("Recognition ON."); };
  recogOffBtn.onclick = () => { recognizing = false; status("Recognition OFF."); };

  captureBtn.onclick = captureSample;
  nameInput.addEventListener("keydown", e => { if (e.key==="Enter") captureSample(); });

  imageInput.onchange = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    await stopCamera();
    const img = await fileToImage(file);
    drawImageToStage(img);
    await detectOnCanvas();
  };

  exportBtn.onclick = exportDataset;
  importInput.onchange = importDataset;
  resetBtn.onclick = resetDataset;

  window.addEventListener("resize", resizeCanvasToVideo);
}

function status(msg){ statusBox.textContent = msg; }

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: {ideal: 1280} }, audio: false });
    video.srcObject = stream;
    await video.play();
    resizeCanvasToVideo();
    status("Camera started. You can enroll or start recognition.");
  } catch (e) {
    console.error(e);
    status("Could not start camera. Check permissions.");
  }
}

async function stopCamera() {
  recognizing = false;
  if (stream) {
    for (const t of stream.getTracks()) t.stop();
    stream = null;
  }
  video.pause();
  video.srcObject = null;
  status("Camera stopped.");
}

function resizeCanvasToVideo(){
  const rect = video.getBoundingClientRect();
  overlay.width = rect.width;
  overlay.height = rect.height;
}

function drawImageToStage(img){
  // fit image inside the video/overlay rectangle
  ctx.clearRect(0,0,overlay.width,overlay.height);
  const {width:W, height:H} = overlay;
  const r = Math.min(W/img.width, H/img.height);
  const w = img.width*r, h = img.height*r;
  const x = (W-w)/2, y = (H-h)/2;
  ctx.drawImage(img, x, y, w, h);
}

function fileToImage(file){
  return new Promise((resolve)=>{
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => resolve(img);
    img.src = url;
  });
}

// ======== Detection / Recognition Loop ========
async function loop(){
  if (!recognizing) return;
  await detectOnCanvas();
  requestAnimationFrame(loop);
}

async function detectOnCanvas(){
  // Decide source: live <video> or the current canvas bitmap itself
  const input = stream ? video : overlay;

  const results = await faceapi
    .detectAllFaces(input, detectorOptions)
    .withFaceLandmarks()
    .withFaceDescriptors();

  // Draw results
  ctx.clearRect(0,0,overlay.width,overlay.height);
  const dims = { width: overlay.width, height: overlay.height };
  const resized = faceapi.resizeResults(results, dims);

  resized.forEach(res => {
    const { box } = res.detection;
    const drawBox = new faceapi.draw.DrawBox(box, { label: labelForDescriptor(res.descriptor) });
    drawBox.draw(overlay);
  });

  if (results.length === 0) status("No face detected.");
  else status(`${results.length} face(s) detected.`);
}

function labelForDescriptor(descriptor){
  if (!matcher) return "Unknown";
  const best = matcher.findBestMatch(descriptor);
  return `${best.label} (${Number(best.distance).toFixed(2)})`;
}

// ======== Enrollment ========
async function captureSample(){
  if (!nameInput.value.trim()){
    status("Enter a person name before capturing.");
    return;
  }
  if (!stream){
    status("Start camera to capture samples.");
    return;
  }

  // detect a single face from the current video frame
  const det = await faceapi
    .detectSingleFace(video, detectorOptions)
    .withFaceLandmarks()
    .withFaceDescriptor();

  if (!det){
    status("No face found — try again.");
    return;
  }

  const label = nameInput.value.trim();
  const entry = labeled.find(l => l.label === label);
  if (!entry){
    labeled.push({ label, descriptors: [ Array.from(det.descriptor) ] });
  } else {
    entry.descriptors.push(Array.from(det.descriptor));
  }

  persistDataset();
  rebuildMatcher();
  renderPeople();
  status(`Captured a sample for "${label}". Try 3–5 samples.`);
}

function rebuildMatcher(){
  if (labeled.length === 0){
    matcher = null; return;
  }
  const labeledDescriptors = labeled.map(l =>
    new faceapi.LabeledFaceDescriptors(
      l.label,
      l.descriptors.map(arr => new Float32Array(arr))
    )
  );
  matcher = new faceapi.FaceMatcher(labeledDescriptors, MATCH_THRESHOLD);
}

function renderPeople(){
  peopleList.innerHTML = "";
  labeled.forEach(l => {
    const li = document.createElement("li");
    li.textContent = `${l.label} — ${l.descriptors.length} sample(s)`;
    peopleList.appendChild(li);
  });
}

// ======== Dataset: Save/Load ========
function persistDataset(){
  localStorage.setItem(LS_KEY, JSON.stringify(labeled));
}
function loadDatasetFromLocalStorage(){
  try{
    const raw = localStorage.getItem(LS_KEY);
    if (!raw) return;
    labeled = JSON.parse(raw);
    rebuildMatcher();
    renderPeople();
    status("Dataset loaded from browser storage.");
  }catch(e){
    console.warn("Failed to load dataset", e);
  }
}

function exportDataset(){
  const blob = new Blob([JSON.stringify(labeled, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = "face-dataset.json"; a.click();
}
function importDataset(e){
  const file = e.target.files?.[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    try{
      labeled = JSON.parse(reader.result);
      persistDataset();
      rebuildMatcher();
      renderPeople();
      status("Dataset imported.");
    }catch(err){
      status("Invalid dataset file.");
    }
  };
  reader.readAsText(file);
}
function resetDataset(){
  labeled = [];
  matcher = null;
  persistDataset();
  renderPeople();
  status("Dataset cleared.");
}
