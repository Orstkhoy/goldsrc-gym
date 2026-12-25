// The tab "Ärzu": what he sees, thinks and wants. The server only passes on the file that he writes while he lives.
(() => {
  const $ = id => document.getElementById(id), css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const el = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; };
  const bytes = b => Uint8Array.from(atob(b), c => c.charCodeAt(0));
  const COLS = 32, ROWS = 18, small = document.createElement("canvas"); small.width = COLS; small.height = ROWS;
  const name = id => id.replace(/_/g, " ");
  let now = null, plan = null, planMap = "", shownThoughts = "", shownDiary = "", shownTalk = "";

  function fit(canvas) {
    const r = canvas.getBoundingClientRect(), k = devicePixelRatio || 1, w = Math.round(r.width * k), h = Math.round(r.height * k);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const ctx = canvas.getContext("2d"); ctx.setTransform(k, 0, 0, k, 0, 0); return [ctx, r.width, r.height];
  }

  const NEAR = {1: [236, 229, 214], 2: [96, 178, 255], 3: [255, 152, 84]}, FAR = {1: [16, 18, 24], 2: [12, 38, 74], 3: [92, 34, 10]};
  function paintEyes() {
    const [ctx, w, h] = fit($("a-eyes")), d = bytes(now.depth), kind = bytes(now.kind), sctx = small.getContext("2d"), img = sctx.createImageData(COLS, ROWS);
    for (let i = 0; i < d.length; i++) {
      const k = NEAR[kind[i]] ? kind[i] : 1, t = Math.min(1, d[i] / 215), row = Math.floor(i / COLS), light = 1 - 0.12 * (row / ROWS);
      for (let c = 0; c < 3; c++) img.data[i * 4 + c] = (NEAR[k][c] * (1 - t) + FAR[k][c] * t) * light;
      img.data[i * 4 + 3] = 255;
    }
    sctx.putImageData(img, 0, 0); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high"; ctx.drawImage(small, 0, 0, w, h);
    ctx.font = "600 12px system-ui, sans-serif"; ctx.textBaseline = "middle"; ctx.lineWidth = 1.5;
    const taken = [];
    for (const s of [...now.sees].sort((a, b) => a.m - b.m)) {
      const wanted = now.wish && now.wish.id === s.id, [x0, y0, x1, y1] = s.box, x = x0 * w, y = y0 * h, bw = Math.max(6, (x1 - x0) * w), bh = Math.max(6, (y1 - y0) * h);
      ctx.strokeStyle = wanted ? "#ffd84d" : "rgba(255,255,255,.55)"; ctx.lineWidth = wanted ? 3 : 1.5; ctx.strokeRect(x, y, bw, bh);
      const label = `${name(s.id)}, ${Math.round(s.m)} m`, lw = ctx.measureText(label).width + 12, lx = Math.max(2, Math.min(w - lw - 2, x + bw / 2 - lw / 2)); let ly = Math.max(12, y - 12);
      while (taken.some(t => Math.abs(t[1] - ly) < 20 && lx < t[0] + t[2] && t[0] < lx + lw) && ly < h - 14) ly += 21;
      taken.push([lx, ly, lw]); ctx.fillStyle = wanted ? "#ffd84d" : "rgba(12,14,18,.78)"; ctx.beginPath(); ctx.roundRect(lx, ly - 10, lw, 20, 6); ctx.fill(); ctx.fillStyle = wanted ? "#191919" : "#ffffff"; ctx.fillText(label, lx + 6, ly + .5);
    }
    const wish = now.wish;
    if (wish) { // an arrow to where he wants to go, also when it is outside of his view
      const a = Math.max(-1, Math.min(1, -wish.angle / 45)), x = w / 2 + a * (w / 2 - 26), y = h - 26, turn = Math.abs(wish.angle) <= 45 ? 0 : wish.angle > 0 ? -Math.PI / 2 : Math.PI / 2;
      ctx.save(); ctx.translate(x, y); ctx.rotate(turn); ctx.fillStyle = "#ffd84d"; ctx.strokeStyle = "rgba(0,0,0,.6)"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(0, -13); ctx.lineTo(11, 10); ctx.lineTo(0, 4); ctx.lineTo(-11, 10); ctx.closePath(); ctx.stroke(); ctx.fill(); ctx.restore();
    }
    ctx.strokeStyle = "rgba(255,255,255,.8)"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(w / 2 - 7, h / 2); ctx.lineTo(w / 2 + 7, h / 2); ctx.moveTo(w / 2, h / 2 - 7); ctx.lineTo(w / 2, h / 2 + 7); ctx.stroke();
  }

  function paintPlace() {
    const [ctx, w, h] = fit($("a-place")), s = 0.16, [x, y, z] = now.at, X = v => w / 2 + (v - x) * s, Y = v => h / 2 - (v - y) * s, floor = Math.floor(z / 160); ctx.clearRect(0, 0, w, h);
    if (plan && planMap === now.map) for (const [cells, size, color] of [[plan.visited, 32, css("--accent-soft")], [plan.walls, 16, css("--wall")]]) {
      ctx.fillStyle = color; for (let i = 0; i < cells.length; i += 3) { if (Math.abs(cells[i + 2] - floor) > 0) continue; const a = X(cells[i] * size), b = Y((cells[i + 1] + 1) * size); if (a > -8 && b > -8 && a < w && b < h) ctx.fillRect(a, b, size * s + .6, size * s + .6); }
    }
    ctx.strokeStyle = css("--accent"); ctx.lineWidth = 2; ctx.beginPath(); for (let i = 0; i < now.trail.length; i += 2) ctx.lineTo(X(now.trail[i]), Y(now.trail[i + 1])); ctx.stroke();
    if (now.wish) { const a = X(now.wish.at[0]), b = Y(now.wish.at[1]); ctx.setLineDash([4, 4]); ctx.strokeStyle = "#d9a400"; ctx.beginPath(); ctx.moveTo(w / 2, h / 2); ctx.lineTo(a, b); ctx.stroke(); ctx.setLineDash([]); ctx.fillStyle = "#ffd84d"; ctx.beginPath(); ctx.arc(a, b, 6, 0, 7); ctx.fill(); ctx.stroke(); }
    ctx.save(); ctx.translate(w / 2, h / 2); ctx.rotate(-now.yaw * Math.PI / 180); ctx.fillStyle = css("--person"); ctx.beginPath(); ctx.moveTo(12, 0); ctx.lineTo(-8, 8); ctx.lineTo(-4, 0); ctx.lineTo(-8, -8); ctx.closePath(); ctx.fill(); ctx.restore();
  }

  function ago(t) { const s = Math.max(0, Math.round(Date.now() / 1000 - t)); return s < 60 ? `${s} s ago` : `${Math.floor(s / 60)} min ago`; }
  function list(box, items, line) { box.replaceChildren(...(items.length ? items.map(line) : [el("p", "Nothing yet.", "muted")])); }
  function does(d) {
    const out = [d.forward > 0 ? "walks forward" : d.forward < 0 ? "walks back" : "stands"]; if (d.side) out.push(d.side > 0 ? "steps right" : "steps left"); if (d.turn) out.push(d.turn > 0 ? "turns left" : "turns right");
    if (d.look) out.push(d.look > 0 ? "looks down" : "looks up"); for (const [bit, text] of [[1, "attacks"], [2, "jumps"], [4, "ducks"], [32, "presses use"]]) if (d.buttons & bit) out.push(text); return out.join(", ");
  }

  const clock = s => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`;
  function drawLesson(l) {
    $("a-school").hidden = !l || now.phone; if (!l || now.phone) return;
    const busy = l.status === "recording", next = l.next; $("a-teach").hidden = busy; $("a-teach").disabled = $("a-again").disabled = !l.can_teach;
    $("a-again").hidden = busy || !l.again; $("a-again").textContent = `Show ${l.again} again`;
    $("a-lesson-state").textContent = {recording: `Recording, ${clock(l.seconds || 0)}`, learned: "Learned", failed: "That did not work"}[l.status] || "";
    if (busy) { $("a-lesson").textContent = `Show him ${l.map}. ${l.why || ""}`; $("a-task").textContent = `${l.task} Close the game when you are done, then he learns from it.`; return; }
    const before = l.status === "learned" ? `${l.words} ${l.steps} steps out of ${clock(l.seconds)} of play. If he is awake, he tries it right now.` : l.status === "failed" ? l.words : "";
    $("a-lesson").textContent = before || "Play GoldSrc Reborn, and he learns your way."; $("a-task").textContent = next ? `Next lesson: ${next.map}. ${next.why || ""} The game opens there and records by itself.` : "";
  }

  function draw() {
    drawLesson(now && now.lesson);
    const awake = now && now.active; $("a-asleep").hidden = !!awake; $("a-awake").hidden = !awake; $("a-sleep").hidden = !awake || now.phone;
    if (!awake) {
      const waking = now && now.waking; $("a-bed").textContent = waking ? "\u00C4rzu is waking up" : "\u00C4rzu is asleep"; $("a-wake").hidden = waking || !now || !now.can_wake || now.phone;
      $("a-how").textContent = waking ? "His mind is loading. That takes up to a minute." : !now || !now.can_wake ? "Wake him up once with the command goldsrc-gym aerzu. After that, there is a button here." : now.phone ? "He can only be woken up on the computer itself." : "Press the button, and you see through his eyes and can read his thoughts.";
      return;
    }
    paintEyes(); paintPlace();
    $("a-map").textContent = now.map; $("a-health").textContent = `Health ${now.health}`; $("a-places").textContent = `${now.places} places found`; $("a-does").textContent = "He " + does(now.does);
    const first = now.thoughts[0]; $("a-thought").textContent = first ? `\u201C${first.text}\u201D` : now.has_mind ? "He is waking up." : "He has no language model right now.";
    $("a-want").textContent = now.wish ? `Wants: ${name(now.wish.id)}, ${Math.round(now.wish.m)} m away` : "Has no goal at the moment"; $("a-note").textContent = now.mind_note || "";
    const share = Math.round(100 * now.moved_by_mind); $("a-moved").textContent = share + "%"; $("a-moved-bar").style.width = share + "%";
    $("a-think").textContent = now.has_mind ? `${now.thinking_s.toFixed(1)} s per thought, ${now.counts.thoughts} thoughts` : "no thoughts";
    $("a-nerve").textContent = now.nerve > 0 ? `grown to ${now.nerve.toFixed(2)}` : "still new, it grows with training";
    $("a-reached").textContent = `${now.counts.reached} of ${now.counts.wishes}`; $("a-deaths").textContent = now.counts.deaths; $("a-situation").textContent = now.situation;
    $("a-letter").hidden = !now.letter; if (now.letter) { $("a-letter-title").textContent = now.letter.subject; $("a-letter-text").textContent = now.letter.text; }
    const t = now.thoughts.slice(1, 16), key = JSON.stringify(t.map(x => x.at)); if (key !== shownThoughts) { shownThoughts = key; list($("a-thoughts"), t, x => { const p = el("div", undefined, "a-line"); p.append(el("span", x.text), el("span", x.want ? name(x.want) : "no goal", x.new ? "chip" : "chip a-old")); return p; }); }
    const said = JSON.stringify(now.talk); if (said !== shownTalk) {
      shownTalk = said; $("a-talk").replaceChildren(...(now.talk || []).flatMap(t => [el("p", t.you, "you"), el("p", t.he || "He is thinking ...", t.he ? "he" : "he muted")])); $("a-talk").scrollTop = $("a-talk").scrollHeight;
    }
    const d = now.diary.slice(0, 14), dkey = JSON.stringify(d.map(x => x.at)) + Math.floor(Date.now() / 5000); if (dkey !== shownDiary) { shownDiary = dkey; list($("a-diary"), d, x => { const p = el("div", undefined, "a-line"); p.append(el("span", x.text), el("span", ago(x.at), "muted num")); return p; }); }
  }

  async function loadPlan() { if (!now || !now.active || $("page-aerzu").hidden) return; const m = now.map; try { const r = await fetch("/api/plan/" + encodeURIComponent(m)); if (r.ok) { plan = await r.json(); planMap = m; } } catch {} }
  async function poll() {
    const open = !$("page-aerzu").hidden && !document.hidden;
    if (open) try { const r = await fetch("/api/aerzu"); if (r.ok) { now = await r.json(); draw(); } } catch {}
    setTimeout(poll, open ? 90 : 700);
  }
  function show(page) { for (const p of ["bots", "aerzu"]) { $("page-" + p).hidden = p !== page; $("to-" + p).setAttribute("aria-selected", p === page); }
    document.body.dataset.page = page;
    try { sessionStorage.setItem("page", page); } catch {} if (page === "bots") dispatchEvent(new Event("resize")); else loadPlan(); }
  const tell = what => fetch("/api/aerzu/" + what, {method: "POST", headers: {"X-GoldSrc-Panel": "1"}});
  $("a-say").onsubmit = async ev => {
    ev.preventDefault(); const box = $("a-words"), text = box.value.trim(); if (!text) return; box.value = "";
    let ok = false; try { ok = (await fetch("/api/aerzu/say", {method: "POST", headers: {"X-GoldSrc-Panel": "1"}, body: text})).ok; } catch {}
    if (!ok) { box.value = text; $("a-note").textContent = "He did not hear that. Is he awake?"; }
  };
  $("a-wake").onclick = () => tell("wake"); $("a-sleep").onclick = () => tell("sleep"); $("a-teach").onclick = () => { $("a-teach").disabled = true; tell("teach"); }; $("a-again").onclick = () => { $("a-again").disabled = true; tell("teach-again"); };
  $("to-bots").onclick = () => show("bots"); $("to-aerzu").onclick = () => show("aerzu");
  let start = "bots"; try { start = sessionStorage.getItem("page") || start; } catch {} if (location.hash === "#aerzu") start = "aerzu"; show(start === "aerzu" ? "aerzu" : "bots");
  setInterval(loadPlan, 1500); poll();
})();
