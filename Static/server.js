// server.js: the browser's line to Server.py. Only ever talks to this computer (127.0.0.1).
window.StackClips = window.StackClips || {};

StackClips.api = {
  async status() {
    const r = await fetch("/api/status");
    if (!r.ok) throw new Error("Server not reachable.");
    return r.json();
  },
  async transcribe(file, s) {
    const body = new FormData();
    body.append("file", file, file.name || "recording.webm");
    body.append("language", s.language);
    body.append("denoise", s.denoise);
    body.append("fillers", s.fillers);
    body.append("silence", s.silence);
    const r = await fetch("/api/transcribe", { method: "POST", body });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || "Transcription failed.");
    return data;
  },
};
