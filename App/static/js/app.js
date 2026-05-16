const form = document.getElementById("inferForm");
const workspace = document.querySelector(".workspace");
const samplePanel = document.querySelector(".sample-panel");
const resultPanel = document.querySelector(".result-panel");
const imageInput = document.getElementById("imageInput");
const dropzone = document.getElementById("dropzone");
const previewImg = document.getElementById("previewImg");
const previewFrame = previewImg.closest(".media-frame");
const annotatedImg = document.getElementById("annotatedImg");
const resultFrame = annotatedImg.closest(".result-frame");
const detBody = document.querySelector("#detTable tbody");
const predictBtn = document.getElementById("predictBtn");
const statusText = document.getElementById("statusText");
const messageText = document.getElementById("messageText");
const detectionCount = document.getElementById("detectionCount");
const fileName = document.getElementById("fileName");
const confInput = document.getElementById("confInput");
const iouInput = document.getElementById("iouInput");
const confValue = document.getElementById("confValue");
const iouValue = document.getElementById("iouValue");
const sampleButtons = document.querySelectorAll(".sample-card");

let selectedSample = null;
let previewObjectUrl = "";

function setStatus(text, state = "") {
  statusText.textContent = text;
  messageText.textContent = text;
  statusText.dataset.state = state;
  messageText.dataset.state = state;
}

function updateRangeLabels() {
  confValue.textContent = Number(confInput.value).toFixed(2);
  iouValue.textContent = Number(iouInput.value).toFixed(2);
}

function resetSettingsToDefaults() {
  confInput.value = confInput.defaultValue;
  iouInput.value = iouInput.defaultValue;
}

function saveDefaultPanelHeight() {
  if (workspace.classList.contains("has-result")) return;

  const defaultHeight = Math.max(
    samplePanel.offsetHeight,
    form.offsetHeight,
    resultPanel.offsetHeight,
  );

  workspace.style.setProperty("--default-panel-height", `${defaultHeight}px`);
}

function setEmptyRow(message) {
  detBody.innerHTML = `
    <tr class="empty-row">
      <td colspan="6">${message}</td>
    </tr>
  `;
}

function resetResult() {
  annotatedImg.removeAttribute("src");
  annotatedImg.alt = "";
  resultFrame.classList.remove("has-image");
  workspace.classList.remove("has-result");
  detectionCount.textContent = "0 detections";
  setEmptyRow("No detections yet.");
  requestAnimationFrame(saveDefaultPanelHeight);
}

function freshImageUrl(url) {
  const separator = url.includes("?") ? "&" : "?";
  return `${url}${separator}t=${Date.now()}`;
}

function clearSampleSelection() {
  selectedSample = null;
  sampleButtons.forEach((button) => {
    button.classList.remove("is-selected");
    button.setAttribute("aria-pressed", "false");
  });
}

function setSelectedFile(file) {
  if (!file) return;

  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
  }

  previewObjectUrl = URL.createObjectURL(file);
  previewImg.src = previewObjectUrl;
  previewImg.alt = "Selected image preview";
  previewFrame.classList.add("has-image");
  fileName.textContent = file.name;
  clearSampleSelection();
  resetResult();
  setStatus("Image ready.");
}

function setSelectedSample(button) {
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = "";
  }

  clearSampleSelection();
  button.classList.add("is-selected");
  button.setAttribute("aria-pressed", "true");

  const sampleUrl = button.dataset.src;
  const sampleName = button.dataset.name;

  selectedSample = {
    url: sampleUrl,
    name: sampleName,
    filename: sampleUrl.split("/").pop(),
  };

  imageInput.value = "";
  previewImg.src = sampleUrl;
  previewImg.alt = `${sampleName} preview`;
  previewFrame.classList.add("has-image");
  fileName.textContent = "Sample selected";
  resetResult();
  setStatus("Sample ready.");
}

async function fileFromSelectedSample() {
  const response = await fetch(selectedSample.url);
  if (!response.ok) {
    throw new Error("Sample image could not be loaded.");
  }

  const blob = await response.blob();
  return new File([blob], selectedSample.filename, {
    type: blob.type || "image/jpeg",
  });
}

function renderDetections(detections) {
  detectionCount.textContent = `${detections.length} detection${detections.length === 1 ? "" : "s"}`;

  if (detections.length === 0) {
    setEmptyRow("No detections found.");
    return;
  }

  detBody.innerHTML = "";
  for (const detection of detections) {
    const row = document.createElement("tr");
    const confidence = `${(Number(detection.confidence) * 100).toFixed(1)}%`;

    row.innerHTML = `
      <td>
        <span class="class-tag">
          <span class="class-dot" aria-hidden="true"></span>
          ${detection.class_name} (${detection.class_id})
        </span>
      </td>
      <td>${confidence}</td>
      <td>${detection.xmin}</td>
      <td>${detection.ymin}</td>
      <td>${detection.xmax}</td>
      <td>${detection.ymax}</td>
    `;
    detBody.appendChild(row);
  }
}

confInput.addEventListener("input", updateRangeLabels);
iouInput.addEventListener("input", updateRangeLabels);
window.addEventListener("resize", saveDefaultPanelHeight);

imageInput.addEventListener("change", () => {
  setSelectedFile(imageInput.files[0]);
});

sampleButtons.forEach((button) => {
  button.addEventListener("click", () => {
    setSelectedSample(button);
  });
});

for (const eventName of ["dragenter", "dragover"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.add("is-dragover");
  });
}

for (const eventName of ["dragleave", "drop"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.remove("is-dragover");
  });
}

dropzone.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files[0];
  if (!file) return;

  const transfer = new DataTransfer();
  transfer.items.add(file);
  imageInput.files = transfer.files;
  setSelectedFile(file);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const uploadedFile = imageInput.files[0];
  if (!uploadedFile && !selectedSample) {
    setStatus("Choose an image first.", "error");
    return;
  }

  predictBtn.disabled = true;
  setStatus("Running prediction...", "busy");
  setEmptyRow("Waiting for model output...");
  detectionCount.textContent = "Processing";
  annotatedImg.removeAttribute("src");
  annotatedImg.alt = "";
  resultFrame.classList.remove("has-image");
  workspace.classList.remove("has-result");

  try {
    const predictionFile = uploadedFile || await fileFromSelectedSample();
    const formData = new FormData();
    formData.append("image", predictionFile);
    formData.append("conf", confInput.value);
    formData.append("iou", iouInput.value);

    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (!response.ok) {
      setStatus(data.error || "Prediction failed.", "error");
      setEmptyRow("Prediction failed.");
      return;
    }

    annotatedImg.src = freshImageUrl(data.annotated_image_url);
    annotatedImg.alt = "Image with prediction boxes";
    resultFrame.classList.add("has-image");
    workspace.classList.add("has-result");
    renderDetections(data.detections);
    setStatus(`Prediction complete. Found ${data.detections.length} detection${data.detections.length === 1 ? "" : "s"}.`, "success");
  } catch (error) {
    console.error(error);
    setStatus("Network or server error. Check that the app is still running.", "error");
    setEmptyRow("Network or server error.");
  } finally {
    predictBtn.disabled = false;
  }
});

resetSettingsToDefaults();
updateRangeLabels();
resetResult();
saveDefaultPanelHeight();
