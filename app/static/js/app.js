import { ApiError, createScan, deleteScan, processScan } from "./api.js";
import { CameraController } from "./camera.js";
import { CornerEditor } from "./corner-editor.js";

const elements = {
  screens: {
    idle: document.querySelector("#screen-idle"),
    camera: document.querySelector("#screen-camera"),
    editor: document.querySelector("#screen-editor"),
    result: document.querySelector("#screen-result"),
  },
  fileInput: document.querySelector("#file-input"),
  chooseFile: document.querySelector("#choose-file-button"),
  openCamera: document.querySelector("#open-camera-button"),
  cameraUpload: document.querySelector("#camera-upload-button"),
  closeCamera: document.querySelector("#close-camera-button"),
  capture: document.querySelector("#capture-button"),
  cameraVideo: document.querySelector("#camera-video"),
  cameraMessage: document.querySelector("#camera-message"),
  dropZone: document.querySelector("#drop-zone"),
  detectionMessage: document.querySelector("#detection-message"),
  editorCanvas: document.querySelector("#editor-canvas"),
  resetCorners: document.querySelector("#reset-corners-button"),
  process: document.querySelector("#process-button"),
  cancelEdit: document.querySelector("#cancel-edit-button"),
  resultImage: document.querySelector("#result-image"),
  resultSize: document.querySelector("#result-size"),
  modeControl: document.querySelector("#mode-control"),
  download: document.querySelector("#download-button"),
  reedit: document.querySelector("#reedit-button"),
  finish: document.querySelector("#finish-button"),
  busy: document.querySelector("#busy-overlay"),
  busyMessage: document.querySelector("#busy-message"),
  status: document.querySelector("#status-message"),
};

const state = {
  screen: "idle",
  task: null,
  processed: null,
  mode: "enhanced",
  editorLoaded: false,
  busy: false,
};
const camera = new CameraController(elements.cameraVideo);
const editor = new CornerEditor({ canvas: elements.editorCanvas });

function setScreen(name) {
  Object.entries(elements.screens).forEach(([key, screen]) => {
    screen.hidden = key !== name;
  });
  state.screen = name;
}

function setBusy(active, message = "正在处理") {
  state.busy = active;
  elements.busy.hidden = !active;
  elements.busyMessage.textContent = message;
  elements.process.disabled = active;
  elements.capture.disabled = active;
}

function clearError() {
  elements.status.hidden = true;
  elements.status.textContent = "";
}

function showError(error) {
  const message =
    error instanceof ApiError
      ? error.message
      : error?.message || "处理失败，请重试";
  elements.status.textContent = message;
  elements.status.hidden = false;
}

async function cleanupActiveTask() {
  const taskId = state.task?.task_id;
  if (!taskId) return;
  state.task = null;
  try {
    await deleteScan(taskId);
  } catch {
    // The server TTL is the final cleanup guarantee.
  }
}

async function resetApplication() {
  camera.close();
  await cleanupActiveTask();
  state.task = null;
  state.processed = null;
  state.mode = "enhanced";
  state.editorLoaded = false;
  elements.fileInput.value = "";
  clearError();
  setScreen("idle");
}

async function showEditor(
  created,
  message = created.detection.message,
) {
  await editor.load(created.preview_url, created.corners);
  state.editorLoaded = true;
  elements.detectionMessage.textContent = message;
  setScreen("editor");
}

function showResult(processed) {
  state.processed = processed;
  elements.resultSize.textContent = `${processed.image.width} × ${processed.image.height} px`;
  switchMode("enhanced");
  setScreen("result");
}

async function handleFile(file) {
  if (!file || state.busy) return;
  camera.close();
  clearError();
  setBusy(true, "正在检测文档边缘");
  try {
    await cleanupActiveTask();
    const created = await createScan(file);
    state.task = created;
    state.processed = null;
    state.editorLoaded = false;
    if (created.detection.review_required) {
      await showEditor(created);
    } else {
      // The backend owns the confidence threshold; the browser only follows its
      // review decision and immediately submits the returned normalized corners.
      setBusy(true, "正在校正并生成扫描件");
      try {
        const processed = await processScan(created.task_id, created.corners);
        showResult(processed);
      } catch (error) {
        if (error instanceof ApiError && error.code === "TASK_NOT_FOUND") {
          throw error;
        }
        // Keep the uploaded task and detected corners usable when automatic
        // processing fails instead of forcing the user to upload the image again.
        await showEditor(created, "自动校正未完成，请确认四角");
        showError(error);
      }
    }
  } catch (error) {
    if (error instanceof ApiError && error.code === "TASK_NOT_FOUND")
      state.task = null;
    showError(error);
    if (state.screen !== "camera") setScreen("idle");
  } finally {
    elements.fileInput.value = "";
    setBusy(false);
  }
}

async function openCamera() {
  if (state.busy) return;
  clearError();
  elements.cameraMessage.textContent = "";
  setScreen("camera");
  try {
    await camera.open();
  } catch (error) {
    elements.cameraMessage.textContent =
      error?.name === "NotAllowedError"
        ? "摄像头权限未开启"
        : error?.message || "摄像头不可用";
  }
}

async function captureImage() {
  if (state.busy) return;
  setBusy(true, "正在获取照片");
  try {
    const file = await camera.capture();
    camera.close();
    setBusy(false);
    await handleFile(file);
  } catch (error) {
    showError(error);
    setBusy(false);
  }
}

async function processDocument() {
  if (!state.task || state.busy) return;
  clearError();
  setBusy(true, "正在生成扫描件");
  try {
    const processed = await processScan(
      state.task.task_id,
      editor.getCorners(),
    );
    showResult(processed);
  } catch (error) {
    if (error instanceof ApiError && error.code === "TASK_NOT_FOUND") {
      state.task = null;
      showError(new Error("扫描任务已过期，请重新上传"));
      setScreen("idle");
    } else {
      showError(error);
      setScreen("editor");
    }
  } finally {
    setBusy(false);
  }
}

function switchMode(mode) {
  if (!state.processed?.results?.[mode]) return;
  state.mode = mode;
  elements.modeControl.querySelectorAll("button").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
  });
  const url = state.processed.results[mode];
  elements.resultImage.src = `${url}?v=${Date.now()}`;
  elements.download.href = `${url}?download=1`;
}

elements.chooseFile.addEventListener("click", () => elements.fileInput.click());
elements.cameraUpload.addEventListener("click", () =>
  elements.fileInput.click(),
);
elements.fileInput.addEventListener("change", () =>
  handleFile(elements.fileInput.files?.[0]),
);
elements.openCamera.addEventListener("click", openCamera);
elements.closeCamera.addEventListener("click", () => {
  camera.close();
  setScreen("idle");
});
elements.capture.addEventListener("click", captureImage);
elements.resetCorners.addEventListener("click", () => editor.reset());
elements.process.addEventListener("click", processDocument);
elements.cancelEdit.addEventListener("click", resetApplication);
elements.reedit.addEventListener("click", async () => {
  if (!state.task || state.busy) return;
  clearError();
  if (state.editorLoaded) {
    // Manual workflows retain the user's adjusted points in the existing canvas.
    setScreen("editor");
    return;
  }
  setBusy(true, "正在打开校正工具");
  try {
    await showEditor(state.task);
  } catch (error) {
    showError(error);
  } finally {
    setBusy(false);
  }
});
elements.finish.addEventListener("click", resetApplication);
elements.modeControl.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-mode]");
  if (button) switchMode(button.dataset.mode);
});

for (const eventName of ["dragenter", "dragover"]) {
  elements.dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    elements.dropZone.classList.add("is-dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  elements.dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    elements.dropZone.classList.remove("is-dragging");
  });
}
elements.dropZone.addEventListener("drop", (event) =>
  handleFile(event.dataTransfer?.files?.[0]),
);

window.addEventListener("pagehide", () => {
  const taskId = state.task?.task_id;
  if (taskId)
    fetch(`/api/scans/${taskId}`, { method: "DELETE", keepalive: true });
  camera.close();
});

setScreen("idle");
