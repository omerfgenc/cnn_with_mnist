import { predict, prepareWeights } from "./model.js";
import { renderArchitecture } from "./architecture.js";

const $ = selector => document.querySelector(selector);
const canvas = $("#ink");
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const small = document.createElement("canvas");
small.width = small.height = 28;
const scaled = small.getContext("2d", { willReadFrequently: true });
const api = $('meta[name="mnist-api"]')?.content;
const result = $("#result");
const color = "#4659d9";
let stroke = null, selected = null, requestId = 0;

function centerInput(arr) {
  let totalMass = 0;
  let sumX = 0;
  let sumY = 0;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = arr[y * 28 + x];
      totalMass += v;
      sumX += x * v;
      sumY += y * v;
    }
  }
  if (totalMass === 0) return arr;

  const shiftX = Math.round(13.5 - sumX / totalMass);
  const shiftY = Math.round(13.5 - sumY / totalMass);
  if (shiftX === 0 && shiftY === 0) return arr;

  const shifted = new Float32Array(784);
  for (let y = 0; y < 28; y++) {
    const ny = y + shiftY;
    if (ny < 0 || ny >= 28) continue;
    for (let x = 0; x < 28; x++) {
      const nx = x + shiftX;
      if (nx < 0 || nx >= 28) continue;
      shifted[ny * 28 + nx] = arr[y * 28 + x];
    }
  }
  return shifted;
}

function drawingInput() {
  const { width, height } = canvas;
  const { data } = ctx.getImageData(0, 0, width, height);
  let left = width, top = height, right = -1, bottom = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (data[(y * width + x) * 4 + 3] <= 10) continue;
      left = Math.min(left, x);
      top = Math.min(top, y);
      right = Math.max(right, x);
      bottom = Math.max(bottom, y);
    }
  }
  if (right < 0) return null;
  const w = right - left + 1, h = bottom - top + 1;
  const scale = 20 / Math.max(w, h);
  const dw = Math.max(1, Math.round(w * scale)), dh = Math.max(1, Math.round(h * scale));
  scaled.clearRect(0, 0, 28, 28);
  scaled.imageSmoothingQuality = "high";
  scaled.drawImage(canvas, left, top, w, h, (28 - dw) >> 1, (28 - dh) >> 1, dw, dh);
  const pixels = scaled.getImageData(0, 0, 28, 28).data;
  return centerInput(Float32Array.from({length: 784}, (_, i) => pixels[i * 4 + 3] / 255));
}

async function loadModel() {
  const response = await fetch(api ? api + "health" : "weights.json");
  if (!response.ok) throw Error();
  if (!api) return prepareWeights(await response.json());
}
let model = loadModel().catch(() => null);

async function infer(input) {
  const weights = await model;
  if (weights === null) throw Error("Model yüklenemedi");
  if (!api) return predict(input, weights);
  const mask = scaled.createImageData(28, 28);
  input.forEach((v, i) => mask.data[i * 4 + 3] = Math.round(v * 255));
  scaled.putImageData(mask, 0, 0);
  const response = await fetch(api + "predict", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({image: small.toDataURL(), preprocessed: true}),
  });
  if (!response.ok) throw Error();
  return response.json();
}

const showProbs = $("#show-probs");
showProbs.onclick = () => $("#probabilities").showModal();

function percent(value) {
  if (value > 0 && value < 0.01) return "< %0,01";
  if (value > 99.99 && value < 100) return "> %99,99";
  return "%" + value.toLocaleString("tr-TR", {maximumFractionDigits: 2});
}

function showDistribution(probabilities, prediction) {
  const rows = probabilities.map((value, digit) => {
    const row = document.createElement("div");
    row.classList.toggle("best", digit === prediction);
    row.innerHTML = '<span></span><div><div></div></div><span></span>';
    row.firstChild.textContent = digit;
    row.querySelector("div div").style.width = value + "%";
    row.lastChild.textContent = percent(value);
    return row;
  });
  $("#bars").replaceChildren(...rows);
  showProbs.hidden = false;
}

async function recognize() {
  const id = ++requestId;
  const input = selected === null ? drawingInput() : Float32Array.from(pixels(selected), v => v / 255);
  if (!input) return;
  const timer = setTimeout(() => {
    if (id === requestId) result.textContent = "Tahmin hesaplanıyor…";
  }, 180);
  try {
    const {prediction, confidence, probabilities} = await infer(input);
    if (id !== requestId) return;
    const digit = document.createElement("strong");
    const score = document.createElement("span");
    digit.textContent = prediction;
    score.textContent = percent(confidence);
    showDistribution(probabilities, prediction);
    result.replaceChildren("Tahmin", digit, score);
    if (selected !== null) {
      const label = document.createElement("span");
      label.textContent = "Etiket " + labels[selected];
      result.append(label);
    }
  } catch {
    if (id !== requestId) return;
    result.textContent = "Tahmin alınamadı.";
    $("#retry").hidden = false;
  } finally {
    clearTimeout(timer);
  }
}
$("#retry").onclick = () => {
  $("#retry").hidden = true;
  model = loadModel();
  recognize();
};

function clearResult() {
  requestId++;
  result.replaceChildren();
  showProbs.hidden = true;
  $("#retry").hidden = true;
}
function clear() {
  clearResult();
  selected = stroke = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $("#hint").hidden = false;
}
$("#clear").onclick = clear;

function draw(e) {
  const rect = canvas.getBoundingClientRect();
  const x = (e.clientX - rect.left) * canvas.width / rect.width;
  const y = (e.clientY - rect.top) * canvas.height / rect.height;
  ctx.beginPath();
  ctx.moveTo(stroke.x ?? x, stroke.y ?? y);
  ctx.lineTo(x, y);
  ctx.stroke();
  stroke.x = x;
  stroke.y = y;
}
ctx.lineWidth = 38;
ctx.lineCap = "round";
ctx.strokeStyle = color;
canvas.onpointerdown = e => {
  if (stroke || e.button !== 0) return;
  if (selected !== null) clear();
  else clearResult();
  $("#hint").hidden = true;
  stroke = { id: e.pointerId };
  canvas.setPointerCapture(e.pointerId);
  draw(e);
};
canvas.onpointermove = e => {
  if (stroke?.id === e.pointerId) draw(e);
};
function finish(e) {
  if (stroke?.id !== e.pointerId) return;
  if (e.type === "pointerup") draw(e);
  stroke = null;
  recognize();
}
canvas.onpointerup = canvas.onpointercancel = canvas.onlostpointercapture = finish;

for (const dialog of document.querySelectorAll("dialog")) {
  dialog.querySelector(".close").onclick = () => dialog.close();
  dialog.onclick = e => {
    const r = dialog.getBoundingClientRect();
    if (e.target === dialog && (e.clientX < r.left || e.clientX > r.right ||
        e.clientY < r.top || e.clientY > r.bottom)) dialog.close();
  };
}
$("#show-model").onclick = () => {
  if (!$("#network").children.length) renderArchitecture($("#network"), $("#detail"));
  $("#model").showModal();
};

// The test split contains 10,000 labels followed by the corresponding 28 × 28 masks.
const count = 10000, pageSize = 60;
let labels, images, matches = [], page = 1, loading = false;
const pixels = index => images.subarray(index * 784, (index + 1) * 784);

function paint(target, index, color = [39, 40, 62]) {
  const c = target.getContext("2d");
  const image = c.createImageData(28, 28);
  pixels(index).forEach((alpha, i) => {
    image.data.set(color, 4 * i);
    image.data[4 * i + 3] = alpha;
  });
  c.putImageData(image, 0, 0);
}

function useSample(index) {
  $("#dataset").close();
  clear();
  selected = index;
  $("#hint").hidden = true;
  paint(small, index, [70, 89, 217]);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(small, 0, 0, canvas.width, canvas.height);
  recognize();
}

function thumbnail(index) {
  const button = document.createElement("button");
  const tile = document.createElement("canvas");
  tile.width = tile.height = 28;
  paint(tile, index);
  button.title = `Örnek #${index + 1} · Etiket ${labels[index]}`;
  button.setAttribute("aria-label", button.title);
  button.append(tile);
  button.onclick = () => useSample(index);
  return button;
}

function showPage(number) {
  const total = Math.ceil(matches.length / pageSize);
  page = Math.min(total, Math.max(1, Math.floor(number) || 1));
  const start = (page - 1) * pageSize;
  const list = matches.slice(start, start + pageSize);
  $("#tiles").replaceChildren(...list.map(thumbnail));
  $("#counter").textContent = `${start + 1}–${start + list.length} / ${matches.length.toLocaleString("tr-TR")}`;
  $("#page").max = total;
  $("#page").value = page;
  $("#pages").textContent = "/ " + total;
  $("#prev").disabled = page === 1;
  $("#next").disabled = page === total;
}
$("#prev").onclick = () => showPage(page - 1);
$("#next").onclick = () => showPage(page + 1);
$("#page").onchange = e => showPage(e.target.value);
$("#page").onkeydown = e => { if (e.key === "Enter") e.target.blur(); };

async function loadData() {
  loading = true;
  $("#counter").textContent = "Yükleniyor…";
  try {
    const response = await fetch("assets/mnist-test.bin");
    if (!response.ok) throw Error();
    const stream = response.body.pipeThrough(new DecompressionStream("gzip"));
    const bytes = new Uint8Array(await new Response(stream).arrayBuffer());
    if (bytes.length !== count * 785) throw Error();
    labels = bytes.subarray(0, count);
    images = bytes.subarray(count);
  } catch {
    $("#counter").textContent = "Görseller yüklenemedi. Pencereyi yeniden açarak tekrar deneyin.";
    return;
  } finally {
    loading = false;
  }
  $(".pager").hidden = false;
  for (let d = -1; d < 10; d++) {
    const button = document.createElement("button");
    button.textContent = d === -1 ? "Tümü" : d;
    button.onclick = () => {
      for (const b of $("#filters").children) b.setAttribute("aria-pressed", b === button);
      matches = Array.from(labels.keys()).filter(i => d === -1 || labels[i] === d);
      showPage(1);
    };
    $("#filters").append(button);
  }
  $("#filters button").click();
}
$("#show-data").onclick = () => {
  $("#dataset").showModal();
  if (!images && !loading) loadData();
};
