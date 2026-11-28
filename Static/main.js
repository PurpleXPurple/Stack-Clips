// main.js: settings, status badge, transcription and recording for every page.
(() => {
  const $ = (s) => document.querySelector(s);
  const KEY = "stackclips.settings";
  const defaults = { language: "auto", denoise: true, fillers: true, silence: true, checkUpdates: false };
  const settings = { ...defaults, ...JSON.parse(localStorage.getItem(KEY) || "{}") };
  const save = () => localStorage.setItem(KEY, JSON.stringify(settings));
  let version = null;

  // ----- status badge
  async function showStatus() {
    const badge = $("#status");
    if (!badge) return;
    try {
      const s = await StackClips.api.status();
      version = s.version;
      badge.dataset.state = s.ready ? "ready" : "loading";
      badge.textContent = s.ready ? `Model ready on ${s.device}` : "Model is loading";
      if (!s.ready) setTimeout(showStatus, 2000);
      checkUpdate();
    } catch {
      badge.dataset.state = "";
      badge.textContent = "Server not running. Start Server.py.";
    }
  }

  async function checkUpdate(manual) {
    const box = $("#update");
    if (!version || (!settings.checkUpdates && !manual)) return;
    try {
      const { latest, newer } = await StackClips.updater.check(version);
      if (box) {
        box.hidden = !(newer || manual);
        box.textContent = newer ? `Version ${latest} is available on GitHub.` : "You have the latest version.";
      }
    } catch (e) {
      if (manual && box) { box.hidden = false; box.textContent = e.message; }
    }
  }

  // ----- settings controls (voice menu); on other pages they simply do not exist
  document.querySelectorAll("[data-setting]").forEach((el) => {
    const k = el.dataset.setting;
    if (el.type === "checkbox") el.checked = settings[k]; else el.value = settings[k];
    el.addEventListener("change", () => {
      settings[k] = el.type === "checkbox" ? el.checked : el.value;
      save();
      if (k === "checkUpdates" && el.checked) checkUpdate();
    });
  });
  $("#check-now")?.addEventListener("click", () => checkUpdate(true));

  // ----- transcription
  let file = null;
  const run = $("#run"), notice = $("#notice"), result = $("#result");

  function setFile(f) {
    file = f;
    if ($("#file-name")) $("#file-name").textContent = f ? f.name : "Drop an audio or video file here";
    if (run) run.disabled = !f;
  }

  async function transcribe() {
    if (!file) return;
    notice.hidden = true; result.hidden = true;
    if (run) run.disabled = true;
    $("#progress").hidden = false;
    try {
      const r = await StackClips.api.transcribe(file, settings);
      $("#text").textContent = r.text || "(no speech found)";
      const s = r.stats;
      $("#st-before").textContent = fmt(s.original_s);
      $("#st-after").textContent = fmt(s.final_s);
      $("#st-fillers").textContent = (s.fillers_removed || []).length;
      $("#audio").src = `/api/audio/${r.id}`;
      $("#dl-audio").href = `/api/audio/${r.id}`;
      result.hidden = false; result.classList.remove("reveal"); void result.offsetWidth; result.classList.add("reveal");
    } catch (e) {
      notice.textContent = e.message; notice.dataset.kind = "error"; notice.hidden = false;
    } finally {
      $("#progress").hidden = true;
      if (run) run.disabled = !file;
    }
  }
  const fmt = (sec) => (sec >= 60 ? `${Math.floor(sec / 60)}m ${Math.round(sec % 60)}s` : `${sec}s`);

  const drop = $("#drop");
  if (drop) {
    const input = $("#file");
    drop.addEventListener("click", () => input.click());
    drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    input.addEventListener("change", () => input.files[0] && setFile(input.files[0]));
    ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && setFile(e.dataTransfer.files[0]));
  }
  run?.addEventListener("click", transcribe);
  $("#copy")?.addEventListener("click", async (e) => {
    await navigator.clipboard.writeText($("#text").textContent);
    e.target.textContent = "Copied"; setTimeout(() => (e.target.textContent = "Copy text"), 1500);
  });
  $("#dl-text")?.addEventListener("click", () => {
    const a = Object.assign(document.createElement("a"), {
      href: URL.createObjectURL(new Blob([$("#text").textContent], { type: "text/plain" })), download: "transcript.txt" });
    a.click(); URL.revokeObjectURL(a.href);
  });

  // ----- microphone (voice menu)
  const rec = $("#rec");
  if (rec) {
    let recorder, chunks = [], t0, tick;
    rec.addEventListener("click", async () => {
      if (recorder && recorder.state === "recording") { recorder.stop(); return; }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        recorder = new MediaRecorder(stream); chunks = [];
        recorder.ondataavailable = (e) => chunks.push(e.data);
        recorder.onstop = () => {
          stream.getTracks().forEach((t) => t.stop());
          clearInterval(tick); $("#rec-row").classList.remove("recording");
          rec.textContent = "Record again";
          setFile(new File(chunks, "recording.webm", { type: recorder.mimeType }));
          transcribe();
        };
        recorder.start(); t0 = Date.now(); rec.textContent = "Stop and transcribe";
        $("#rec-row").classList.add("recording");
        tick = setInterval(() => {
          const s = Math.floor((Date.now() - t0) / 1000);
          $("#timer").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
        }, 250);
      } catch {
        notice.textContent = "Microphone access was blocked. Allow it in your browser's site settings and try again.";
        notice.dataset.kind = "error"; notice.hidden = false;
      }
    });
  }

  StackClips.settings = settings;
  showStatus();
})();
