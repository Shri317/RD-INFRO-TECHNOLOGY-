const VEHICLES = ["car", "truck", "bus", "motorcycle", "bicycle"];
const BAGS = ["backpack", "handbag", "suitcase"];

function sum(obj, keys) {
  return keys.reduce((n, k) => n + (obj[k] || 0), 0);
}

function setText(id, value) {
  document.getElementById(id).textContent = value;
}

function updateClock() {
  const now = new Date();
  setText("clock", now.toLocaleDateString() + "  " + now.toLocaleTimeString());
}

function drawBars(totals) {
  const groups = [
    { name: "People", cls: "person", n: totals.person || 0 },
    { name: "Vehicles", cls: "vehicle", n: sum(totals, VEHICLES) },
    { name: "Bags", cls: "bag", n: sum(totals, BAGS) },
  ];
  const max = Math.max(1, ...groups.map((g) => g.n));
  const box = document.getElementById("bars");

  if (groups.every((g) => g.n === 0)) {
    box.innerHTML = '<div class="empty">Waiting for detections...</div>';
    return;
  }
  box.innerHTML = groups
    .map(
      (g) =>
        '<div class="bar-row"><div class="top"><span>' + g.name + "</span><span>" + g.n + "</span></div>" +
        '<div class="track"><div class="fill ' + g.cls + '" style="width:' + (g.n / max) * 100 + '%"></div></div></div>'
    )
    .join("");
}

async function loadStats() {
  try {
    const s = await (await fetch("/api/stats")).json();
    setText("s-people", s.current.person || 0);
    setText("s-vehicles", sum(s.current, VEHICLES));
    setText("s-zone", s.in_zone);
    setText("s-fps", s.fps);
    drawBars(s.total_unique);
  } catch (e) {
    /* server busy, try again next time */
  }
}

async function loadEvents() {
  try {
    const rows = await (await fetch("/api/events")).json();
    setText("alert-count", rows.length);
    const box = document.getElementById("alerts");
    if (!rows.length) {
      box.innerHTML = '<div class="empty">No alerts yet</div>';
      return;
    }
    box.innerHTML = rows
      .map(
        (r) =>
          '<div class="alert">' +
          '<a href="/snapshots/' + r.snapshot + '" target="_blank"><img src="/snapshots/' + r.snapshot + '" alt="snapshot"></a>' +
          '<div class="txt"><b>' + r.event + "</b>" +
          "<span>" + r.object + " #" + r.track_id + "</span>" +
          '<span class="t">' + r.time + "</span></div></div>"
      )
      .join("");
  } catch (e) {}
}

document.getElementById("zone-toggle").addEventListener("change", (e) => {
  fetch("/api/zone", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled: e.target.checked }),
  });
});

updateClock();
setInterval(updateClock, 1000);
setInterval(loadStats, 1000);
setInterval(loadEvents, 3000);
loadStats();
loadEvents();
