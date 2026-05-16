console.log("app.js loaded");  

const form = document.getElementById("inferForm");
const imageInput = document.getElementById("imageInput");
const previewImg = document.getElementById("previewImg");
const annotatedImg = document.getElementById("annotatedImg");
const conf = document.getElementById("conf");
const iou = document.getElementById("iou");
const confVal = document.getElementById("confVal");
const iouVal = document.getElementById("iouVal");
const detBody = document.querySelector("#detTable tbody");

conf.addEventListener("input", () => {
  confVal.textContent = (+conf.value).toFixed(2);
});

iou.addEventListener("input", () => {
  iouVal.textContent = (+iou.value).toFixed(2);
});

imageInput.addEventListener("change", () => {
  const f = imageInput.files[0];
  if (!f) return;
  previewImg.src = URL.createObjectURL(f);
});

form.addEventListener("submit", async (e) => {
  
  e.preventDefault();

  const f = imageInput.files[0];
  if (!f) {
    alert("Pick an image");
    return;
  }

  const fd = new FormData();
  fd.append("image", f);
  fd.append("conf", conf.value);
  fd.append("iou", iou.value);

  detBody.innerHTML = "";
  annotatedImg.removeAttribute("src");

  try {
    const resp = await fetch("/predict", {
      method: "POST",
      body: fd,
    });

    const data = await resp.json();

    if (!resp.ok) {
      alert(data.error || "Prediction failed");
      return;
    }

    annotatedImg.src = data.annotated_image_url;

    for (const d of data.detections) {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${d.class_name} (${d.class_id})</td>
        <td>${d.confidence}</td>
        <td>${d.xmin}</td>
        <td>${d.ymin}</td>
        <td>${d.xmax}</td>
        <td>${d.ymax}</td>
      `;
      detBody.appendChild(tr);
    }
  } catch (err) {
    console.error(err);
    alert("Network or server error");
  }
});
