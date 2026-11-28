// updater.js: optional update check. Off by default, because it is the only thing in
// Stack-Clips that contacts another server (GitHub). Turn it on in the voice menu.
StackClips.updater = {
  repo: "PurpleXPurple/Stack-Clips",
  async check(current) {
    const r = await fetch(`https://api.github.com/repos/${this.repo}/releases/latest`);
    if (!r.ok) throw new Error("Could not reach GitHub.");
    const latest = (await r.json()).tag_name || "";
    return { latest, newer: this.compare(latest.replace(/^v/, ""), current) > 0 };
  },
  compare(a, b) {
    const x = a.split(".").map(Number), y = b.split(".").map(Number);
    for (let i = 0; i < 3; i++) {
      const d = (x[i] || 0) - (y[i] || 0);
      if (d) return d;
    }
    return 0;
  },
};
