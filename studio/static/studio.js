const CHIPS = ["female vocals", "male vocals", "dream pop", "indie folk", "piano", "acoustic guitar", "slow", "intimate", "mandopop", "jazz", "ambient", "lo-fi"];
const MODE_LABELS = { const: "Fixed", ramp: "Ramp", tilt: "Tilt", auto: "Auto", smooth: "Smoothed", det: "Metronome" };
const EXAMPLES = [
  {
    name: "Lanterns",
    title: "Paper Lanterns",
    style: "dream pop, female vocals, slow, intimate",
    lyrics: "[Verse]\nPaper lanterns on the stair\nthe evening keeps the hour there\n\n[Chorus]\nHold the light a little longer\nthe street is soft and the night is warmer",
  },
  {
    name: "旧车站",
    title: "旧车站",
    style: "mandopop, female vocals, piano, slow",
    lyrics: "[Verse]\n夜色落在旧车站\n风把灯影吹得很远\n\n[Chorus]\n如果灯还亮着\n我就再站一站",
  },
  {
    name: "Piano",
    title: "A Quiet Room",
    style: "solo piano, ambient, slow",
    instrumental: true,
  },
];

const $ = (id) => document.getElementById(id);
const form = $("form");
const state = { songs: [], open: null, shelfSpl: null,
                token: sessionStorage.getItem("studioToken") || "" };

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function clock(s) {
  s = Math.max(0, Math.round(Number(s) || 0));
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}
async function api(path, opt = {}) {
  const headers = { ...(opt.headers || {}) };
  if (state.token) headers.Authorization = "Bearer " + state.token;
  if (opt.body) headers["Content-Type"] = "application/json";
  const res = await fetch(path, { ...opt, headers });
  if (res.status === 401) {
    $("gate").hidden = false;
    throw new Error("token");
  }
  const text = await res.text();
  const data = text ? JSON.parse(text) : {};
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

const el = (name) => form.elements[name];
function styleParts() {
  return el("style").value.split(",").map((s) => s.trim()).filter(Boolean);
}
function drawChips() {
  const have = new Set(styleParts().map((s) => s.toLowerCase()));
  $("chips").innerHTML = CHIPS.map((c) =>
    `<button type="button" class="${have.has(c) ? "on" : ""}" data-chip="${esc(c)}">${esc(c)}</button>`).join("");
}
function toggleChip(chip) {
  const parts = styleParts();
  const i = parts.findIndex((p) => p.toLowerCase() === chip.toLowerCase());
  if (i >= 0) parts.splice(i, 1);
  else parts.push(chip);
  el("style").value = parts.join(", ");
  drawChips();
  saveForm();
}

// the modes that aim the cursor at a pace target (vae/pace.py)
const AIMING = new Set(["tilt", "auto", "det"]);

function saveForm() {
  const d = Object.fromEntries(new FormData(form));
  sessionStorage.setItem("studioForm", JSON.stringify(d));
}
function loadForm() {
  try {
    const d = JSON.parse(sessionStorage.getItem("studioForm") || "{}");
    for (const el of form.elements) if (el.name && d[el.name] != null) {
      if (el.type === "checkbox") el.checked = d[el.name] === "on" || d[el.name] === true;
      else if (el.name === "cfg" && (d[el.name] === "off" || d[el.name] === "none")) el.value = "0";
      else el.value = d[el.name];
    }
  } catch { /* keep the empty form */ }
  showSliders();
}

function showSliders() {
  for (const name of ["variations", "cfg", "adv_temp", "adv_temp_end", "spl"]) {
    const input = el(name);
    if (!input || input.type !== "range") continue;
    const min = Number(input.min);
    const max = Number(input.max);
    const v = Number(input.value);
    const pct = max > min ? ((v - min) / (max - min)) * 100 : 0;
    input.style.setProperty("--fill", pct + "%");
    input.setAttribute("aria-valuenow", String(v));
    input.setAttribute("aria-valuetext", name === "cfg" && v === 0 ? "off" : String(v));
  }
  $("variations-out").textContent = el("variations").value;
  const cfg = Number(el("cfg").value);
  $("cfg-out").textContent = cfg === 0 ? "off" : String(Math.round(cfg * 10) / 10);
  $("adv_temp-out").textContent = String(Math.round(Number(el("adv_temp").value) * 10) / 10);
  $("adv_temp_end-out").textContent = String(Math.round(Number(el("adv_temp_end").value) * 10) / 10);
  // the second temperature only exists for Ramp
  $("pace-end").hidden = el("adv_mode").value !== "ramp";
  // only the aiming modes have a pace target to set; the rest follow the logits
  $("letter-time").hidden = !AIMING.has(el("adv_mode").value);
  const spl = Number(el("spl").value);
  $("spl-out").textContent = spl > 0 ? spl.toFixed(2) + " s" : "model";
  el("spl").setAttribute("aria-valuetext", spl > 0 ? spl.toFixed(2) + " seconds per letter"
    : (el("adv_mode").value === "tilt" ? "model pace measured over 38.4 seconds" : "model pace measured over 19.2 seconds"));
}

let audio = null;
let audioKey = "";
function stopAudio() {
  if (audio) { audio.pause(); }
}

function wave(canvas, peaks, at) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 300;
  const h = 64;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const n = peaks.length || 1;
  const bw = w / n;
  peaks.forEach((p, i) => {
    const bh = Math.max(2, (p / 255) * (h - 8));
    g.fillStyle = i / n < at ? "#e4a15a" : "rgba(246,241,234,0.28)";
    g.fillRect(i * bw + 0.5, (h - bh) / 2, Math.max(1, bw - 1.2), bh);
  });
}

function renderShelf() {
  const list = state.songs;
  $("count").textContent = list.length ? String(list.length) : "";
  if (!list.length) {
    $("shelf").innerHTML = `<p class="empty">Nothing on the shelf yet.</p>`;
    return;
  }
  $("shelf").innerHTML = list.map((s) => {
    const end = s.takes?.[0]?.end || s.takes?.[0]?.dur;
    const sub = [s.style, end ? clock(end) : ""].filter(Boolean).join(" · ");
    return `<button type="button" class="item${s.id === state.open ? " on" : ""}" data-id="${esc(s.id)}"><b>${esc(s.title || "Untitled")}</b><small>${esc(sub)}</small></button>`;
  }).join("");
}

function lineButtons(take) {
  return (take.lines || []).filter((ln) => ln.text).map((ln, i) =>
    `<button type="button" data-i="${i}" data-t="${ln.t_in ?? ""}">${esc(ln.text)}</button>`).join("");
}

function renderStage(song) {
  const stage = $("stage");
  if (!song) { stage.hidden = true; stage.innerHTML = ""; return; }
  stage.hidden = false;
  const takes = song.takes || [];
  const pace = song.adv_mode && song.adv_mode !== "const"
    ? "pace " + (MODE_LABELS[song.adv_mode] || song.adv_mode) : "";
  const sub = [song.style || (song.instrumental ? "instrumental" : ""), pace].filter(Boolean).join(" · ");
  stage.innerHTML = `
    <div class="stage-h">
      <div>
        <h2>${esc(song.title || "Untitled")}</h2>
        <p class="hint">${esc(sub)}${song.trimmed ? " · the prompt was trimmed to the context" : ""}</p>
      </div>
      <div class="tools">
        <button type="button" class="ghost" id="del">Delete</button>
      </div>
    </div>
    <div class="takes">
      ${takes.map((t, i) => `
        <article class="take${t.best ? " best" : ""}" data-take="${i}">
          <div class="take-h">
            <b>${t.best ? "Best take" : "Take " + (i + 1)}</b>
            <span class="meta">seed ${t.seed} · ${clock(t.end || t.dur)}${t.score != null ? " · " + Number(t.score).toFixed(2) : ""}</span>
          </div>
          <div class="transport">
            <button type="button" class="play" data-play="${i}" aria-label="Play take ${i + 1}">▶</button>
            <canvas class="wave" data-wave="${i}"></canvas>
          </div>
          <div class="lyr" data-lyr="${i}">${lineButtons(t)}</div>
          <a class="ghost" href="/audio/${encodeURIComponent(song.id)}/${t.file}?download=1" download>Download</a>
        </article>`).join("")}
    </div>
    <details class="prompt"><summary>What the model read</summary><pre>${esc(song.prompt || "")}</pre></details>`;
  takes.forEach((t, i) => {
    const c = stage.querySelector(`[data-wave="${i}"]`);
    if (c) wave(c, t.peaks || [], 0);
  });
}

async function openSong(id, scroll) {
  state.open = id;
  renderShelf();
  const song = await api("/api/songs/" + encodeURIComponent(id));
  state.detail = song;
  renderStage(song);
  if (scroll) $("stage").scrollIntoView({ behavior: "smooth", block: "start" });
}

function bindAudio(song) {
  const stage = $("stage");
  const tick = () => {
    if (!audio || !state.detail) return;
    const i = Number(audioKey);
    const take = state.detail.takes[i];
    if (!take) return;
    const at = audio.duration ? audio.currentTime / audio.duration : 0;
    const c = stage.querySelector(`[data-wave="${i}"]`);
    if (c) wave(c, take.peaks || [], at);
    const btn = stage.querySelector(`[data-play="${i}"]`);
    if (btn) btn.textContent = audio.paused ? "▶" : "❚❚";
    let on = -1;
    (take.lines || []).forEach((ln, k) => {
      if (ln.t_in == null) return;
      const end = ln.t_out == null ? 1e9 : ln.t_out;
      if (audio.currentTime >= ln.t_in && audio.currentTime < end) on = k;
    });
    const box = stage.querySelector(`[data-lyr="${i}"]`);
    if (!box) return;
    box.querySelectorAll("button").forEach((b) => {
      const hit = Number(b.dataset.i) === on;
      b.classList.toggle("on", hit);
      if (hit && box.dataset.on !== String(on) && !box.dataset.hold) {
        const top = b.offsetTop;
        const bottom = top + b.offsetHeight;
        if (top < box.scrollTop) box.scrollTop = top;
        else if (bottom > box.scrollTop + box.clientHeight) box.scrollTop = bottom - box.clientHeight;
      }
    });
    box.dataset.on = String(on);
  };
  if (audio) {
    audio.ontimeupdate = tick;
    audio.onplay = audio.onpause = audio.onended = tick;
  }
}

async function togglePlay(i) {
  const take = state.detail?.takes?.[i];
  if (!take) return;
  const key = String(i);
  if (!audio || audioKey !== key) {
    if (audio) audio.pause();
    audio = new Audio(`/audio/${encodeURIComponent(state.detail.id)}/${take.file}`);
    audioKey = key;
    bindAudio(state.detail);
  }
  if (audio.paused) await audio.play();
  else audio.pause();
}

function barPercent(job) {
  const span = job.blocks > 0 ? Math.max(0, Math.min(1, job.block / job.blocks)) : null;
  if (job.phase === "generate") return span == null ? null : 2 + 86 * span;
  if (job.phase === "prompt") return 2;
  if (job.phase === "decode") return 88 + 8 * (span == null ? 0 : span);
  if (job.phase === "save") return 98;
  if (job.phase === "done") return 100;
  return span == null ? null : 100 * span;
}

function setBusy(status) {
  const job = status.job;
  const loading = status.phase === "loading";
  const busy = status.phase === "busy";
  const go = $("go");
  go.disabled = loading || status.phase === "error";
  go.textContent = busy ? "Stop" : loading ? "Warming up" : "Make the song";
  go.dataset.mode = busy ? "stop" : "go";
  const box = $("progress");
  if (busy && job) {
    box.hidden = false;
    $("progress-text").textContent = job.message || "Arranging";
    const wrap = $("bar").parentElement;
    const pct = barPercent(job);
    if (pct == null) {
      wrap.classList.add("ind");
      wrap.removeAttribute("aria-valuenow");
      $("bar").style.width = "";
    } else {
      wrap.classList.remove("ind");
      wrap.setAttribute("aria-valuenow", String(Math.round(pct)));
      $("bar").style.width = Math.min(100, pct) + "%";
    }
  } else if (!busy) {
    box.hidden = true;
  }
  const gpu = (status.gpu || "").replace("NVIDIA GeForce ", "");
  const bits = [status.ckpt, status.step != null ? "step " + status.step : "", gpu, status.message].filter(Boolean);
  const el = $("status");
  el.textContent = status.phase === "error" ? (status.error || status.message) : bits.join(" · ");
  el.classList.toggle("bad", status.phase === "error");
}

let seenJob = "";
async function poll() {
  let status;
  try { status = await api("/api/status"); }
  catch (e) { if (e.message !== "token") console.warn(e); return; }
  if (status.shelf_spl !== state.shelfSpl) {
    state.shelfSpl = status.shelf_spl;   // the shelf moves as songs land
    showSliders();
  }
  setBusy(status);
  const job = status.job;
  if (job && job.phase === "done" && job.song_id && seenJob !== job.id + job.phase) {
    seenJob = job.id + job.phase;
    await refresh();
    await openSong(job.song_id, true);
  }
  if (job && (job.phase === "error" || job.phase === "cancelled") && seenJob !== job.id + job.phase) {
    seenJob = job.id + job.phase;
    if (job.error) $("progress-text").textContent = job.error;
  }
}
async function refresh() {
  const data = await api("/api/songs");
  state.songs = data.songs || [];
  renderShelf();
}

form.addEventListener("input", saveForm);
form.addEventListener("change", saveForm);
el("instrumental").addEventListener("change", () => {
  const on = el("instrumental").checked;
  el("lyrics").disabled = on;
  el("dur").disabled = !on;
  $("hint").textContent = on
    ? "No vocal. The length is the whole piece, with a short fade at the end."
    : "Section tags such as [Verse] and [Chorus] stay in the prompt. They are not sung.";
});
el("cfg").addEventListener("input", () => {
  if (Number(el("cfg").value) === 0) el("adv_temp").value = "1";
  showSliders();
  saveForm();
});
el("variations").addEventListener("input", showSliders);
el("adv_temp").addEventListener("input", showSliders);
el("adv_temp_end").addEventListener("input", showSliders);
el("spl").addEventListener("input", showSliders);
el("adv_mode").addEventListener("change", () => { showSliders(); saveForm(); });
form.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if ($("go").dataset.mode === "stop") {
    await api("/api/cancel", { method: "POST" });
    return;
  }
  const body = {
    title: el("title").value, style: el("style").value, lyrics: el("lyrics").value,
    instrumental: el("instrumental").checked,
    variations: Number(el("variations").value),
    cfg: Math.round(Number(el("cfg").value) * 10) / 10 || "off",
    adv_mode: el("adv_mode").value,
    adv_temp: Number(el("adv_temp").value),
  };
  if (el("snapshot_fade").value) body.snapshot_fade = Number(el("snapshot_fade").value);
  if (el("adv_mode").value === "ramp") body.adv_temp_end = Number(el("adv_temp_end").value);
  if (AIMING.has(el("adv_mode").value) && Number(el("spl").value) > 0)
    body.spl = Number(el("spl").value);
  if (el("instrumental").checked) body.dur = Number(el("dur").value);
  try {
    stopAudio();
    await api("/api/generate", { method: "POST", body: JSON.stringify(body) });
    seenJob = "";
    poll();
  } catch (e) {
    if (e.message !== "token") alert(e.message);
  }
});

$("chips").addEventListener("click", (ev) => {
  const b = ev.target.closest("[data-chip]");
  if (b) toggleChip(b.dataset.chip);
});
$("examples").innerHTML = EXAMPLES.map((ex, i) => `<button type="button" data-ex="${i}">${esc(ex.name)}</button>`).join("");
$("examples").addEventListener("click", (ev) => {
  const b = ev.target.closest("[data-ex]");
  if (!b) return;
  const ex = EXAMPLES[Number(b.dataset.ex)];
  el("title").value = ex.title || "";
  el("style").value = ex.style || "";
  el("lyrics").value = ex.lyrics || "";
  el("instrumental").checked = !!ex.instrumental;
  el("instrumental").dispatchEvent(new Event("change"));
  drawChips();
  saveForm();
});
const lyricHold = new WeakMap();
function holdLyric(box) {
  box.dataset.hold = "1";
  clearTimeout(lyricHold.get(box));
  lyricHold.set(box, setTimeout(() => { delete box.dataset.hold; }, 2000));
}
$("stage").addEventListener("wheel", (ev) => {
  const box = ev.target.closest?.(".lyr");
  if (box) holdLyric(box);
}, { passive: true });
$("stage").addEventListener("pointerdown", (ev) => {
  const box = ev.target.closest?.(".lyr");
  if (box) holdLyric(box);
});
$("shelf").addEventListener("click", (ev) => {
  const b = ev.target.closest("[data-id]");
  if (b) openSong(b.dataset.id, true).catch((e) => alert(e.message));
});
$("stage").addEventListener("click", async (ev) => {
  const play = ev.target.closest("[data-play]");
  const line = ev.target.closest(".lyr button");
  const waveEl = ev.target.closest("[data-wave]");
  const del = ev.target.closest("#del");
  if (play) { try { await togglePlay(Number(play.dataset.play)); } catch (e) { alert(e.message); } }
  if (line && line.dataset.t && audio && audioKey === line.closest("[data-lyr]").dataset.lyr) {
    audio.currentTime = Number(line.dataset.t);
    if (audio.paused) audio.play();
  }
  if (waveEl && audio && audioKey === waveEl.dataset.wave && audio.duration) {
    const r = waveEl.getBoundingClientRect();
    audio.currentTime = ((ev.clientX - r.left) / r.width) * audio.duration;
  }
  if (del && state.open) {
    if (del.dataset.arm !== "1") {
      del.dataset.arm = "1";
      del.textContent = "Confirm delete";
      setTimeout(() => { del.dataset.arm = ""; del.textContent = "Delete"; }, 2500);
      return;
    }
    await api("/api/songs/" + encodeURIComponent(state.open), { method: "DELETE" });
    stopAudio();
    state.open = null;
    renderStage(null);
    refresh();
  }
});
document.addEventListener("keydown", (ev) => {
  if (ev.code !== "Space" || ev.metaKey || ev.ctrlKey) return;
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  if (!audio) return;
  ev.preventDefault();
  if (audio.paused) audio.play(); else audio.pause();
});
$("gate-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  state.token = $("token").value.trim();
  sessionStorage.setItem("studioToken", state.token);
  $("gate").hidden = true;
  boot();
});

function boot() {
  loadForm();
  drawChips();
  el("instrumental").dispatchEvent(new Event("change"));
  refresh().catch(() => {});
  poll();
  if (!boot.timer) boot.timer = setInterval(poll, 800);
}
boot();
