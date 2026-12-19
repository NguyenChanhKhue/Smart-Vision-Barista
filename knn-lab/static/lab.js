"use strict";

const $ = id => document.getElementById(id);
const choices = [...document.querySelectorAll(".choice")];
const names = Object.fromEntries(choices.map(b => [b.dataset.key, b.textContent.trim()]));
const verdicts = {
  MATCH: ["Khớp món", "check"],
  MISMATCH: ["Sai món", "close"],
  REVIEW: ["Cần xem lại", "info"],
};
let expected = choices[0].dataset.key;
let current = null;
let previewURL;
let limit = "";
let requestID = 0;
let errorTimer;
const log = [];

function node(tag, text, cls) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}

function error(message) {
  clearTimeout(errorTimer);
  $("error").textContent = message;
  $("error").hidden = false;
  errorTimer = setTimeout(() => { $("error").hidden = true; }, 5500);
}

function badge(code) {
  const [text, icon] = verdicts[code];
  const tag = node("span", undefined, "badge " + code);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "#icon-" + icon);
  svg.append(use);
  tag.append(svg, text);
  return tag;
}

function showPhoto(url, title) {
  $("large").src = url;
  $("large").alt = title;
  $("caption").textContent = title;
  $("lightbox").showModal();
}

function renderAnalysis(result) {
  const {predicted, decision, k, neighbors, histogram, nearest_distance: distance} = result;
  const status = badge(decision);
  status.id = "status";
  $("status").replaceWith(status);
  $("prediction").textContent = names[predicted];
  $("explanation").textContent = {
    MATCH: "Dự đoán trùng với món bạn đã chọn.",
    MISMATCH: "Bạn chọn " + names[result.expected] + " nhưng mô hình dự đoán " + names[predicted] + ".",
    REVIEW: {
      distance: "Khoảng cách vượt ngưỡng " + result.threshold?.toFixed(4) + ". Đặt ly vào giữa và chụp lại.",
      small: "Ảnh quá nhỏ. Chụp lại ở độ phân giải cao hơn.",
      exposure: "Ảnh quá sáng hoặc quá tối. Điều chỉnh ánh sáng và chụp lại.",
      blur: "Ảnh mờ hoặc thiếu chi tiết. Hãy lấy nét lại.",
      vote: "Các mẫu gần nhất chưa đồng thuận. Hãy kiểm tra lại ly.",
    }[result.reason],
  }[decision];
  $("distance").textContent = distance.toFixed(4);
  $("duration").textContent = result.latency_ms.toFixed(2) + " ms";
  $("votes").textContent = Math.round(k * result.score) + " / " + k;
  $("note").textContent = k === 1 ?
    "Với K = 1, mẫu gần nhất quyết định kết quả. Một phiếu không có nghĩa là chắc chắn 100%." :
    "Tỷ lệ phiếu cho biết mức đồng thuận của các mẫu gần nhất, không phải xác suất dự đoán đúng.";
  $("neighbors").replaceChildren(...neighbors.map((item, i) => {
    const url = "/neighbor/" + item.index;
    const title = names[item.label] + " · " + item.distance.toFixed(4);
    const button = node("button", undefined, "neighbor" + (i < k ? " voting" : ""));
    button.title = "Xem mẫu " + (i + 1) + " · " + title;
    const image = node("img");
    image.src = url;
    image.alt = "";
    const details = node("span", undefined, "line");
    details.append(node("span", names[item.label]), node("small", item.distance.toFixed(4)));
    button.append(image, node("span", "#" + (i + 1) + (i < k ? " · Bỏ phiếu" : ""), "rank"), details);
    button.onclick = () => showPhoto(url, title);
    return button;
  }));
  $("nearHint").textContent = "Sắp xếp theo khoảng cách Euclid tăng dần. Chỉ " + k + " mẫu đầu tiên tham gia bỏ phiếu.";
  $("hsv").src = "data:image/png;base64," + result.hsv;
  $("chart").replaceChildren();
  const channels = [
    ["H · Tông màu", 0, 18, i => "hsl(" + (i * 20 + 10) + " 70% 46%)"],
    ["S · Độ bão hòa", 18, 34, i => "hsl(19 " + (8 + i * 6) + "% 51%)"],
    ["V · Độ sáng", 34, 50, i => "hsl(0 0% " + (8 + i * 5.5) + "%)"],
  ];
  for (const [title, start, end, color] of channels) {
    const row = node("div", undefined, "channel");
    const bars = node("div", undefined, "bars");
    histogram.slice(start, end).forEach((value, i) => {
      const bar = node("div");
      bar.style.height = (value * 100) + "%";
      bar.style.background = color(i);
      bar.title = "Khoảng " + (i + 1) + " · " + (value * 100).toFixed(2) + "%";
      bars.append(bar);
    });
    row.append(node("span", title), bars);
    $("chart").append(row);
  }
}

function selectChoice(key) {
  expected = key;
  choices.forEach(b => b.setAttribute("aria-pressed", String(b.dataset.key === key)));
}

async function analyze(input, record = true) {
  const id = ++requestID;
  current = input;
  $("loading").hidden = false;
  $("error").hidden = true;
  $("verdict").style.opacity = "0.45";
  try {
    const blob = await input.blob;
    if (!blob.size || blob.size > 12 * 1024 * 1024) throw Error("Chọn ảnh có dung lượng từ 1 byte đến 12 MB.");
    if (id !== requestID) return;
    const params = new URLSearchParams({expected, limit});
    const response = await fetch("/analyze?" + params, {method: "POST", body: blob});
    const result = await response.json();
    if (id !== requestID) return;
    if (!response.ok) throw Error(result.error || "Không thể phân tích ảnh.");
    if (previewURL) URL.revokeObjectURL(previewURL);
    previewURL = URL.createObjectURL(blob);
    $("preview").src = $("backdrop").src = previewURL;
    $("source").textContent = input.title + " · " + result.width + " × " + result.height;
    renderAnalysis(result);
    current = {blob, title: input.title, expected, limit};
    if (record) {
      log.unshift({time: new Date().toLocaleTimeString("vi-VN"), source: input.title,
        expected, predicted: result.predicted, decision: result.decision, distance: result.nearest_distance});
      if (log.length > 20) log.pop();
      refreshLog();
    }
  } catch (e) {
    if (id !== requestID) return;
    current = lastSuccess;
    if (current) {
      selectChoice(current.expected);
      limit = current.limit;
    }
    error(e instanceof TypeError ? "Không kết nối được với ứng dụng. Kiểm tra máy chủ KNN." : e.message);
  } finally {
    if (id === requestID) {
      if (current?.blob instanceof Blob && current.expected) lastSuccess = current;
      $("loading").hidden = true;
      $("verdict").style.opacity = "";
    }
  }
}

let lastSuccess = null;
function sample(key, record = true) {
  const blob = fetch("/sample/" + key).then(response => {
    if (!response.ok) throw Error("Không đọc được ảnh mẫu.");
    return response.blob();
  });
  analyze({blob, title: "Ảnh mẫu · " + names[key]}, record);
}

function useFile(file) {
  if (!file) return;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    error("Chọn ảnh JPG, PNG hoặc WebP.");
    return;
  }
  analyze({blob: file, title: file.name});
}

function refreshLog() {
  $("clear").disabled = !log.length;
  if (!log.length) {
    $("log").replaceChildren(node("p", "Chưa có lần kiểm thử nào trong phiên này."));
    return;
  }
  const table = node("table");
  const head = table.createTHead().insertRow();
  for (const label of ["Giờ", "Ảnh", "Món đã chọn", "Dự đoán", "Khoảng cách", "Kết quả"]) head.append(node("th", label));
  const body = table.createTBody();
  for (const item of log) {
    const row = body.insertRow();
    for (const value of [item.time, item.source, names[item.expected], names[item.predicted], item.distance.toFixed(4)]) {
      row.insertCell().textContent = value;
    }
    row.insertCell().append(badge(item.decision));
  }
  $("log").replaceChildren(table);
}

function switchTabs(a, b, first, second) {
  for (const id of [a, b]) $(id).onclick = () => {
    $(first).hidden = id !== a;
    $(second).hidden = id !== b;
    $(a).classList.toggle("active", id === a);
    $(b).classList.toggle("active", id === b);
  };
}

switchTabs("tester", "past", "workspace", "history");
switchTabs("nearTab", "colorTab", "nearPanel", "colorPanel");
$("clear").onclick = () => { log.length = 0; refreshLog(); };
$("expand").onclick = () => { if (previewURL) showPhoto(previewURL, $("source").textContent); };
$("choose").onclick = () => $("file").click();
for (const id of ["file", "captureFile"]) $(id).onchange = e => {
  useFile(e.target.files[0]);
  e.target.value = "";
};
$("frame").ondragover = e => { e.preventDefault(); $("frame").classList.add("drag"); };
$("frame").ondragleave = () => $("frame").classList.remove("drag");
$("frame").ondrop = e => {
  e.preventDefault();
  $("frame").classList.remove("drag");
  useFile(e.dataTransfer.files[0]);
};
for (const button of choices) button.onclick = () => {
  if (expected === button.dataset.key) return;
  selectChoice(button.dataset.key);
  if (current) analyze(current);
};
for (const button of document.querySelectorAll("[data-open]")) button.onclick = () => {
  $("limit").value = limit;
  $(button.dataset.open).showModal();
};
for (const button of document.querySelectorAll(".close")) button.onclick = () => button.closest("dialog").close();
for (const button of document.querySelectorAll("[data-sample]")) button.onclick = () => {
  $("examples").close();
  sample(button.dataset.sample);
};
$("settings").onsubmit = e => {
  e.preventDefault();
  limit = $("limit").value;
  $("config").close();
  if (current) analyze(current);
};

const video = $("video");
function stopCamera() {
  video.srcObject?.getTracks().forEach(track => track.stop());
  video.srcObject = null;
  $("snap").disabled = true;
}
$("cameraDialog").onclose = stopCamera;
window.addEventListener("pagehide", stopCamera);
$("openCamera").onclick = async () => {
  if (!navigator.mediaDevices?.getUserMedia) return $("captureFile").click();
  $("cameraDialog").showModal();
  $("cameraInfo").textContent = "Đang chờ quyền sử dụng camera…";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({video: {facingMode: {ideal: "environment"}}, audio: false});
    if (!$("cameraDialog").open) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    video.srcObject = stream;
    await video.play();
    $("cameraInfo").textContent = "Đặt một ly vào giữa khung hình.";
    $("snap").disabled = false;
  } catch {
    stopCamera();
    $("cameraInfo").textContent = "Camera không khả dụng. Kiểm tra quyền camera hoặc chọn ảnh có sẵn.";
  }
};
$("snap").onclick = () => {
  if (!video.videoWidth || !video.videoHeight) return;
  const canvas = node("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  $("cameraDialog").close();
  canvas.toBlob(blob => blob ? analyze({blob, title: "Ảnh chụp"}) : error("Không chụp được ảnh."), "image/jpeg", .95);
};
$("fallback").onclick = () => {
  $("cameraDialog").close();
  $("captureFile").click();
};
refreshLog();
sample(expected, false);
