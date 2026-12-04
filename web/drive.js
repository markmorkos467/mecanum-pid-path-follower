// Keyboard driving on the Live page: the "Drive" panel (W/A/S/D/Q/E, speed, enable/disable).
// The browser side of src/web_drive.py, which explains the dead-man heartbeat and the slew limit.
// It builds its panel inside <div id="drive-panel"> and keeps all its names inside this function,
// so it can't clash with the Live page's own script. Element ids all start with "dk-".
(function () {
  const root = document.getElementById("drive-panel");
  if (!root) return;
  root.innerHTML = `
    <h2>Drive</h2>
    <button id="dk-toggle" class="primary dk-wide">Enable driving</button>
    <div id="dk-state" class="muted" style="margin:6px 0 0;text-align:center">driving off</div>
    <p id="dk-error" class="bad" style="margin:6px 0 0"></p>
    <div class="dk-pad">
      <div class="dk-key" data-k="q"><b>Q</b><span>turn left</span></div>
      <div class="dk-key" data-k="w"><b>W</b><span>forward</span></div>
      <div class="dk-key" data-k="e"><b>E</b><span>turn right</span></div>
      <div class="dk-key" data-k="a"><b>A</b><span>slide left</span></div>
      <div class="dk-key" data-k="s"><b>S</b><span>back</span></div>
      <div class="dk-key" data-k="d"><b>D</b><span>slide right</span></div>
    </div>
    <p id="dk-focus" class="warn" style="text-align:center;display:none;margin:0 0 8px">This page lost the
      keyboard focus, so the robot stopped. Click on the page to drive again.</p>
    <label for="dk-scale">Speed <b id="dk-scale-v">100%</b> <span class="muted">(+ / − keys)</span></label>
    <input type="range" id="dk-scale" min="0.3" max="1.5" step="0.1" value="1">
    <div class="muted" id="dk-speeds" style="margin-top:4px;font-size:12px">-</div>
    <div class="stat" style="margin-top:8px"><span>Cmd fwd / left</span><b id="dk-v">-</b></div>
    <div class="stat"><span>Cmd turn</span><b id="dk-w">-</b></div>
    <div class="stat"><span>Wheels (fl fr bl br)</span><b id="dk-wheels">-</b></div>
    <div class="stat"><span>Motor battery</span><b id="dk-batt">-</b></div>
    <p class="muted" style="margin:8px 0 0;font-size:12px">Hold keys to drive; let go to stop. W+A goes diagonally,
      W+Q curves, <b>Space</b> stops at once, arrow keys work too. You can also hold the buttons with the mouse
      or a finger. Enabling opens the RoboClaws, so <code>run_real.py</code> can't use them until you disable
      (or after <span id="dk-idle">120</span> s without keys). If this page stops talking for
      <span id="dk-deadman">0.4</span> s, the robot stops.</p>
    <p class="warn" style="margin:6px 0 0;font-size:12px">Nothing stops the robot at the floor edge while you
      drive: watch the pink outline on the floor.</p>`;

  const $ = id => document.getElementById(id);
  const KEYMAP = { w: "w", a: "a", s: "s", d: "d", q: "q", e: "e",
                   arrowup: "w", arrowdown: "s", arrowleft: "q", arrowright: "e" };
  let held = new Set(), enabled = false, busy = false, speeds = null;

  function post(body) {
    return fetch("/api/drive", { method: "POST", headers: { "Content-Type": "application/json" },
                                  body: JSON.stringify(body) }).then(r => r.json());
  }
  const scale = () => parseFloat($("dk-scale").value);
  function showKeys() {
    root.querySelectorAll(".dk-key").forEach(k => k.classList.toggle("held", held.has(k.dataset.k)));
  }
  function send(stop) {
    if (!enabled) return;
    post({ keys: [...held], scale: scale(), stop: !!stop }).then(show).catch(() => {});
  }
  function release() { held.clear(); showKeys(); send(true); }

  // Keyboard: keydown/keyup tell us exactly which keys are held (a terminal can't).
  // Only while driving is enabled, so the keys still scroll the page otherwise.
  window.addEventListener("keydown", ev => {
    if (!enabled || (ev.target.closest && ev.target.closest("input, select, textarea"))) return;
    const k = ev.key.toLowerCase();
    if (k === " ") { ev.preventDefault(); release(); return; }
    if (k === "+" || k === "=") { $("dk-scale").value = Math.min(1.5, scale() + 0.1).toFixed(1); onScale(); return; }
    if (k === "-" || k === "_") { $("dk-scale").value = Math.max(0.3, scale() - 0.1).toFixed(1); onScale(); return; }
    const m = KEYMAP[k];
    if (!m) return;
    ev.preventDefault();                      // arrows would scroll the page
    if (!held.has(m)) { held.add(m); showKeys(); send(); }
  });
  window.addEventListener("keyup", ev => {
    const m = KEYMAP[ev.key.toLowerCase()];
    if (m && held.delete(m)) { showKeys(); send(); }
  });
  // Losing focus means we stop getting keyup events: a held key would stay "held" forever.
  window.addEventListener("blur", () => { if (held.size) $("dk-focus").style.display = "block"; release(); });
  window.addEventListener("focus", () => { $("dk-focus").style.display = "none"; });
  document.addEventListener("visibilitychange", () => { if (document.hidden) release(); });

  // Mouse / touch: press and hold a button.
  root.querySelectorAll(".dk-key").forEach(el => {
    const k = el.dataset.k;
    el.addEventListener("pointerdown", ev => {
      if (!enabled) return;
      el.setPointerCapture(ev.pointerId); held.add(k); showKeys(); send();
    });
    const up = () => { if (held.delete(k)) { showKeys(); send(); } };
    el.addEventListener("pointerup", up); el.addEventListener("pointercancel", up);
  });

  function onScale() { $("dk-scale-v").textContent = Math.round(scale() * 100) + "%"; showSpeeds(); send(); }
  $("dk-scale").addEventListener("input", onScale);
  function showSpeeds() {
    if (!speeds) return;
    const s = scale();
    $("dk-speeds").textContent = `forward ${(speeds[0] * s).toFixed(2)} m/s · sideways ${(speeds[1] * s).toFixed(2)} m/s · ` +
                                 `turn ${(speeds[2] * s * 180 / Math.PI).toFixed(0)}°/s  (teleop.yaml)`;
  }

  $("dk-toggle").addEventListener("click", ev => {
    ev.currentTarget.blur();                  // so Space doesn't "click" the button again
    if (busy) return;
    busy = true; $("dk-toggle").disabled = true;
    release();
    post({ action: enabled ? "disable" : "enable" }).then(show)
      .finally(() => { busy = false; $("dk-toggle").disabled = false; });
  });

  function show(st) {
    enabled = st.enabled;
    root.classList.toggle("dk-on", enabled);
    speeds = st.speeds; showSpeeds();
    $("dk-idle").textContent = Math.round(st.idle_release_s);
    $("dk-deadman").textContent = st.deadman_s;
    $("dk-toggle").textContent = enabled ? "Disable driving (release motors)" : "Enable driving";
    $("dk-toggle").className = "dk-wide " + (enabled ? "dk-danger" : "primary");
    $("dk-state").innerHTML = enabled ? '<span class="good">● driving enabled: hold keys to drive</span>'
                                      : "driving off";
    $("dk-error").textContent = st.error || "";
    const u = st.u || [0, 0, 0];
    $("dk-v").textContent = `${u[0].toFixed(2)} / ${u[1].toFixed(2)} m/s`;
    $("dk-w").textContent = `${(u[2] * 180 / Math.PI).toFixed(0)}°/s`;
    const wm = st.w_meas || [];
    $("dk-wheels").textContent = enabled && wm.some(v => v !== null)
      ? wm.map(v => v === null ? "-" : v.toFixed(1)).join("  ") : "-";
    $("dk-batt").textContent = st.battery ? st.battery.toFixed(1) + " V" : "-";
  }

  // The heartbeat: while enabled, send the held keys every 100 ms even if nothing changed.
  // If these stop (tab closed, laptop asleep, Wi-Fi gone), the robot stops on its own.
  setInterval(() => { if (enabled) send(); }, 100);
  // When not enabled, still refresh the status now and then (e.g. enabled from another tab).
  setInterval(() => { if (!enabled) fetch("/api/drive").then(r => r.json()).then(show).catch(() => {}); }, 1000);
  fetch("/api/drive").then(r => r.json()).then(show).catch(() => {});
})();
