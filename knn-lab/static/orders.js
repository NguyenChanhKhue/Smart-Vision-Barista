"use strict";

const $ = id => document.getElementById(id);
const quantities = [...document.querySelectorAll(".quantity")];
const names = Object.fromEntries(quantities.map(row => [row.dataset.key, row.dataset.name]));
const outcomes = {MATCH:"Khớp món", MISMATCH:"Sai món", REVIEW:"Cần xem lại"};
const reasons = {
  missing: "Chưa tìm thấy ly trong ảnh.", multiple: "Có nhiều ly trong ảnh. Chỉ chụp ly đang chờ.",
  small: "Ảnh quá nhỏ.", exposure: "Ảnh quá tối hoặc quá sáng.",
  blur: "Ảnh mờ hoặc thiếu chi tiết.", distance: "Màu sắc khác xa ảnh huấn luyện.",
  vote: "Các mẫu gần nhất chưa đồng thuận.",
};
let selected, photo, target, lastData, busy = false;
let revision = 0;

function element(tag, text, cls) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (cls) el.className = cls;
  return el;
}

function showError(message = "") {
  $("errorBox").hidden = !message;
  $("errorBox").textContent = message;
}

async function api(path, options = {}) {
  const response = await fetch("/api/orders" + path, {
    cache: "no-store", signal: AbortSignal.timeout(20000), ...options,
  }).catch(() => {throw Error("Mất kết nối. Làm mới để kiểm tra trạng thái đơn trước khi thử lại.");});
  const data = await response.json();
  if (!response.ok) throw Error(data.error || "Không xử lý được yêu cầu.");
  return data;
}

function resetPhoto() {
  if (photo) URL.revokeObjectURL($("photo").src);
  photo = null;
  $("photo").removeAttribute("src");
  $("photo").hidden = $("check").hidden = true;
}

function render(data, id) {
  const {orders, attempts} = data;
  lastData = data;
  const order = orders.find(o => o.id === id) || orders[0];
  selected = order?.id;
  const next = order && !order.ready ? "/" + selected + "/cups/" + (order.completed + 1) : null;
  if (target !== next) resetPhoto();
  target = next;
  const tickets = orders.map(o => {
    const button = element("button", "", "ticket");
    button.setAttribute("aria-pressed", String(o === order));
    const line = element("span", "#" + o.id, "line");
    line.append(element("span", o.ready ? "Đã duyệt" : o.completed + "/" + o.items.length + " ly",
      "badge " + (o.ready ? "MATCH" : "REVIEW")));
    button.append(line, element("small", o.items.map(key => names[key]).join(" · ")));
    button.onclick = () => {
      if (busy) return;
      revision++;
      render(lastData, o.id);
    };
    return button;
  });
  $("tickets").replaceChildren(...(tickets.length ? tickets : [element("p", "Chưa có đơn nào.")]));
  $("empty").hidden = !!order;
  $("capture").hidden = !target;
  $("ticket").textContent = order ? "Đơn #" + order.id : "Chưa có đơn";
  $("progress").textContent = order ? (order.ready ? "Đã duyệt" :
    "Ly " + (order.completed + 1) + " / " + order.items.length) : "";
  $("items").replaceChildren();
  if (order) {
    order.items.forEach((key, i) => $("items").append(element("span",
      (i < order.completed ? "✓ " : (i+1) + ". ") + names[key],
      i < order.completed ? "MATCH" : i === order.completed ? "active" : "")));
    if (target) {
      const key = order.items[order.completed];
      $("drink").textContent = names[key];
      $("sample").src = "/sample/" + key;
    }
  }
  const last = attempts.find(a => a.order_id === selected);
  $("outcome").hidden = !last;
  if (last) {
    const p = last.prediction;
    const message = {
      MATCH: order.ready ? "Đã duyệt đơn. Có thể giao khách." : "Đã duyệt ly này. Tiếp tục với ly bên dưới.",
      MISMATCH: "Sai món. Kiểm tra, pha lại " + names[last.expected] + " và chụp lại.",
      REVIEW: reasons[p.reason] + " Chưa duyệt ly. Kiểm tra thủ công và chụp lại.",
    }[last.decision];
    $("outcome").className = last.decision;
    $("outcome").replaceChildren(element("strong", message));
    if (p.predicted) $("outcome").append(element("small",
      "Ly " + last.cup + " · KNN dự đoán " + names[p.predicted] + " · " +
      Math.round(p.score*p.k) + "/" + p.k + " phiếu · d = " + p.nearest_distance.toFixed(3)));
  }
  const table = element("table", "");
  const head = table.createTHead().insertRow();
  for (const title of ["Giờ", "Đơn", "Ly", "Món đặt", "KNN dự đoán", "Kết quả"]) head.append(element("th", title));
  const body = table.createTBody();
  for (const a of attempts) {
    const row = body.insertRow();
    const time = new Date(a.created.replace(" ", "T") + "Z").toLocaleTimeString("vi-VN");
    for (const text of [time, "#"+a.order_id, a.cup, names[a.expected], names[a.prediction.predicted] ?? "—"]) {
      row.insertCell().textContent = text;
    }
    row.insertCell().append(element("span", outcomes[a.decision], "badge " + a.decision));
  }
  $("log").replaceChildren(attempts.length ? table : element("p","Chưa có ly nào được kiểm tra."));
}

async function refresh(id = selected) {
  const request = ++revision;
  try {
    const data = await api("");
    if (request === revision && (id !== selected || JSON.stringify(lastData) !== JSON.stringify(data))) {
      render(data, id);
    }
  } catch (e) {showError(e.message);}
}

function cart() {
  return quantities.flatMap(row => Array(Number(row.querySelector("output").value)).fill(row.dataset.key));
}
function updateCart() {
  const n = cart().length;
  $("submit").disabled = !n || busy;
  $("submit").textContent = n ? "Nhận đơn · " + n + " ly" : "Nhận đơn";
  for (const row of quantities) {
    const buttons = row.querySelectorAll("button");
    buttons[0].disabled = !Number(row.querySelector("output").value);
    buttons[1].disabled = n >= 20;
  }
}
for (const row of quantities) {
  const count = row.querySelector("output");
  row.querySelectorAll("button").forEach((button, i) => button.onclick = () => {
    count.value = Number(count.value) + (i ? 1 : -1);
    updateCart();
  });
}
$("new").onclick = () => {
  quantities.forEach(row => row.querySelector("output").value = 0);
  updateCart();
  $("composer").showModal();
};
$("example").onclick = () => $("guide").showModal();
for (const b of document.querySelectorAll(".close")) b.onclick = () => b.closest("dialog").close();
$("refresh").onclick = () => {showError(); refresh();};
function lock(value) {
  busy = value;
  revision++;
  for (const id of ["check","new","shoot","upload","refresh","submit"]) $(id).disabled = value;
}
$("create").onsubmit = async e => {
  e.preventDefault();
  if (busy) return;
  const items = cart();
  $("composer").close();
  lock(true);
  showError();
  try {
    const order = await api("", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({items})});
    await refresh(order.id);
    $("tickets").scrollLeft = $("tickets").scrollTop = 0;
  } catch (e) {showError(e.message);}
  finally {lock(false);}
};

for (const [button, input] of [["shoot","camera"],["upload","file"]]) {
  let requested;
  $(button).onclick = () => {requested = target; $(input).click();};
  $(input).onchange = () => {
    const file = $(input).files[0];
    $(input).value = "";
    resetPhoto();
    if (!file) return;
    if (requested !== target) return showError("Đơn đã thay đổi. Vui lòng chụp lại.");
    if (!["image/jpeg","image/png","image/webp"].includes(file.type) || !file.size || file.size > 12*1024*1024) {
      return showError("Chọn ảnh JPG, PNG hoặc WebP tối đa 12 MB.");
    }
    showError();
    photo = file;
    $("photo").src = URL.createObjectURL(file);
    $("photo").hidden = $("check").hidden = false;
  };
}
$("check").onclick = async () => {
  if (!target || !photo || busy) return;
  lock(true);
  showError();
  $("check").textContent = "Đang kiểm tra…";
  try {
    await api(target, {method:"POST", body:photo});
    resetPhoto();
  } catch (e) {showError(e.message);}
  finally {
    await refresh();
    $("check").textContent = "Đã thấy rõ một ly · Kiểm tra";
    lock(false);
  }
};
refresh();
setInterval(() => {
  if (!busy && !photo && !document.hidden && !$("composer").open && !$("guide").open) refresh();
}, 5000);
