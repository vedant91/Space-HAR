// The monitor: takes in the stream of gui/monitor.py, keeps picture and body in step, and shows how the procedure goes.
import { COLOURS, LEFT, RIGHT, Scene, UNDER, fit, mix, skeleton } from "/scene.js";
import { dictated, setup } from "/setup.js";
import { drawTimeline } from "/timeline.js";
import { $, ask, happened, list, minutes, node, put } from "/ui.js";

const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const FINGERS = [0, 1, 2, 3, 4].flatMap(f => [[0, 4 * f + 1], [4 * f + 1, 4 * f + 2], [4 * f + 2, 4 * f + 3], [4 * f + 3, 4 * f + 4]]);
const plain = label => label.replaceAll("_", " ");
const capital = text => text[0].toUpperCase() + text.slice(1);

let state = { phase: "connecting" }, run = null, operator = false, link = false;
let frames = [], poses = [], boxes = [];        // each in order of `t`, seconds of the video or of the camera's clock
let play = null, pace = 1, arrived = 0, heard = 0, shown = null, crewSeen = 0, factsAt = 0;

// ── the stream ───────────────────────────────────────────────────────────

// Reconnects for as long as the page is open: the program behind it may be restarted.
function listen() {
  follow()
    .catch(error => console.warn("stream", error))
    .finally(() => {
      setTimeout(listen, 1000);
      link = false;
      write();
    });
}

async function follow() {
  operator = (await (await fetch("/me")).json()).operator;
  $("tabs").hidden = $("controls").hidden = $("answers").hidden = !operator;
  turnPage();
  await receive((await fetch("/live")).body.getReader());
}

async function receive(reader) {
  let have = new Uint8Array(0);
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    link = true;
    const more = new Uint8Array(have.length + value.length);
    more.set(have);
    more.set(value, have.length);
    have = more;
    for (;;) {
      if (have.length < 5) break;
      const head = new DataView(have.buffer, have.byteOffset), size = head.getUint32(0, true);
      if (have.length < 5 + size) break;
      const body = have.slice(5, 5 + size);
      if (have[4] === 1) picture(body).catch(error => console.warn("picture", error));
      if (have[4] === 2) news(JSON.parse(new TextDecoder().decode(body)));
      have = have.subarray(5 + size);
    }
  }
}

async function picture(body) {
  const t = new DataView(body.buffer).getFloat64(0, true), of = run;
  const bitmap = await createImageBitmap(new Blob([body.subarray(8)], { type: "image/jpeg" }));
  if (of !== run && run !== null && of !== null) return bitmap.close();       // from the run before
  if (frames.length && t < frames[0].t - 1) forget();
  let i = frames.length;
  while (i && frames[i - 1].t > t) i--;
  frames.splice(i, 0, { t, bitmap });
  while (frames.length > 90) frames.shift().bitmap.close();
}

function forget() {
  frames.forEach(f => f !== shown && f.bitmap.close());
  frames = []; poses = []; boxes = [];
  play = null; pace = 1; crewSeen = 0;
}

function news(next) {
  if (next.run !== run) { forget(); run = next.run; }
  if (next.t !== state.t) heard = performance.now();     // of an analysed picture: the monitor also writes without one
  state = next;
  if (state.people) {                                    // also after the end, for a page opened then
    const now = performance.now(), last = poses.at(-1), boxed = boxes.at(-1);
    if (state.people.length) crewSeen = state.clock ?? 0;
    if (last && state.people_t < last.t - 1) forget();
    if (!last || state.people_t > last.t) {
      if (last) {
        const speed = (state.people_t - last.t) / Math.max((now - arrived) / 1000, .001);
        pace += .1 * (Math.min(Math.max(speed, .05), 1.6) - pace);
      }
      arrived = now;
      poses.push({ t: state.people_t, people: state.people });
      if (poses.length > 60) poses.shift();
    }
    if (!boxed || state.t > boxed.t) boxes.push({ t: state.t, boxes: state.boxes });
    if (boxes.length > 60) boxes.shift();
  }
  dictated(state);
  write();
}

// ── in step: the picture runs a moment behind, so that each one meets its own body ──

function advance(now, dt) {
  const newest = poses.at(-1), last = frames.at(-1);
  if (!last) return;
  if (state.phase !== "live") { play = last.t; return; }                      // the end: show the last picture
  const gap = poses.length > 4 ? (newest.t - poses.at(-5).t) / 4 : .15;
  let goal = newest ? newest.t + pace * Math.min((now - arrived) / 1000, .4) - 1.35 * gap : last.t - .1;
  goal = Math.min(Math.max(goal, last.t - 1.2), last.t);                      // a search that is far behind holds nothing up
  if (play === null || Math.abs(goal - play) > 1.5) play = goal;
  play += dt * pace * Math.min(Math.max(1 + 2.5 * (goal - play), .2), 2.5);
  play = Math.min(play, last.t);
}

function pictureAt(t) {
  while (frames.length > 1 && frames[1].t <= t + .004) {
    const old = frames.shift();
    if (old !== shown) old.bitmap.close();
  }
  if (frames.length && frames[0] !== shown) {
    shown?.bitmap.close();
    shown = frames[0];
  }
  return shown;
}

/** The entries of a list on both sides of t, and how far t is on the way between them. */
function around(entries, t) {
  const j = entries.findIndex(e => e.t >= t);
  if (j < 0) return [entries.at(-1), entries.at(-1), 0];
  if (j === 0) return [entries[0], entries[0], 0];
  return [entries[j - 1], entries[j], (t - entries[j - 1].t) / (entries[j].t - entries[j - 1].t)];
}

function peopleAt(t) {
  if (!poses.length) return [];
  const [a, b, k] = around(poses, t);
  if (state.phase === "live" && Math.abs((k > .5 ? b : a).t - t) > .6) return [];
  return b.people.map(p => {
    const q = a.people.find(o => o.id === p.id);
    if (!q || a === b) return p;
    const hands = p.hands.map((h, i) => h && q.hands[i] ? h.map((v, j) => mix(q.hands[i][j], v, k)) : h);
    return { ...p, hands, unit: q.unit + k * (p.unit - q.unit), bones: mix(q.bones, p.bones, k), turns: mix(q.turns, p.turns, k),
             firm: mix(q.firm, p.firm, k), joints: p.joints.map((v, j) => mix(q.joints[j], v, k)) };
  });
}

function boxesAt(t) {
  if (!boxes.length) return [];
  const [a, b, k] = around(boxes, t);
  if (Math.abs(b.t - t) > .6) return [];
  return b.boxes.map(o => {
    const q = a.boxes.find(e => e.label === o.label);
    return q ? { ...o, box: mix(q.box, o.box, k), place: q.place && o.place ? mix(q.place, o.place, k) : o.place } : o;
  });
}

// ── drawing ──────────────────────────────────────────────────────────────

const video = $("video").getContext("2d", { alpha: false }), track = $("track").getContext("2d");

function drawPicture(bitmap, people, found) {
  const { width, height } = fit($("video"), video), size = state.size ?? [1280, 720];
  if (!bitmap) return;
  const k = Math.min(width / size[0], height / size[1]), x0 = (width - size[0] * k) / 2, y0 = (height - size[1] * k) / 2;
  const at = p => [x0 + p[0] * k, y0 + p[1] * k];
  video.drawImage(bitmap, x0, y0, size[0] * k, size[1] * k);
  if ($("show-objects").checked) {
    video.font = `12px ${getComputedStyle(document.body).fontFamily}`;
    video.textBaseline = "middle";
    for (const { label, box, alpha } of found) {
      const [x, y] = at(box), [x1, y1] = at(box.slice(2)), name = capital(plain(label)), wide = video.measureText(name).width + 10;
      const top = label === "main_box" ? y1 - 18 : y - 18 > y0 ? y - 18 : y, left = label === "main_box" ? x1 - wide : x;   // the lid and the small boxes are at its top
      video.globalAlpha = alpha;
      video.strokeStyle = COLOURS[label] ?? COLOURS.main_box; video.lineWidth = 1.5;
      video.strokeRect(x, y, x1 - x, y1 - y);
      video.fillStyle = UNDER; video.fillRect(left, top, wide, 18);
      video.fillStyle = "#e6eaee"; video.fillText(name, left + 5, top + 9.5);
      video.globalAlpha = 1;
    }
  }
  if ($("show-skeleton").checked)
    for (const p of people) {
      skeleton(video, p.joints.map(j => at([j[0] * p.unit + size[0] / 2, size[1] / 2 - j[1] * p.unit])), p.seen, Math.min(Math.max(1.5, p.unit * k * .008), 3));
      p.hands.forEach((hand, i) => {
        if (!hand) return;
        video.strokeStyle = i ? RIGHT : LEFT; video.lineWidth = 1.2;
        video.beginPath();
        for (const [a, b] of FINGERS) if (hand[a][2] > .15 && hand[b][2] > .15) { video.moveTo(...at(hand[a])); video.lineTo(...at(hand[b])); }
        video.stroke();
      });
    }
}

let scene = null, before = performance.now();

function draw(now) {
  requestAnimationFrame(draw);
  if (now - before < 12) return;                         // no more than about 60 a second
  const dt = Math.min((now - before) / 1000, .1);
  before = now;
  advance(now, dt);
  const shot = play === null ? null : pictureAt(play);   // also while another page is open: old pictures must go
  if ($("monitor").hidden) return;
  drawPicture(shot?.bitmap, shot ? peopleAt(shot.t) : [], shot ? boxesAt(shot.t) : []);
  scene?.draw(peopleAt(play ?? 0), boxesAt(play ?? 0), document.querySelector("[name=layer]:checked").value, dt, now, still);
  drawTimeline($("track"), track, {
    steps: steps().map(s => ({ ...s, plan: state.steps?.find(p => p.id === s.id)?.plan ?? 5 })), done: state.done ?? {}, readings: state.readings ?? [],
    marks: (state.events ?? []).filter(e => ["step_skipped", "out_of_sequence"].includes(e.kind)).map(e => e.clock),
    clock: state.clock ?? 0, over: ["ended", "error"].includes(state.phase) || Boolean(state.status?.experiment_complete),
  });
}

// ── words ────────────────────────────────────────────────────────────────

const steps = () => state.status?.steps ?? state.steps ?? [];
const number = id => steps().find(s => s.id === id)?.number ?? id;
const name = id => steps().find(s => s.id === id)?.name ?? "";

const TOLD = {
  step_complete: id => [`Step ${number(id)} confirmed`, "good"],
  step_skipped: id => [`Hold: step ${number(id)} was left out`, "bad"],
  out_of_sequence: id => [`Out of order: step ${number(id)} comes next`, "warn"],
  step_recovered: id => [`Step ${number(id)} corrected, hold released`, "good"],
  experiment_complete: () => ["All steps confirmed", "good"],
  check_paused: () => ["Steps are not being checked: too few pictures", "bad"],
  check_resumed: () => ["Steps are being checked again", "good"],
  camera_lost: () => ["The camera has stopped. Steps are no longer checked", "bad"],
  uncertain: what => [`Unsure near step ${number(what.expected_step_id)}. Please check`, "warn"],
  stopped: () => ["Monitoring stopped by a fault", "bad"],
  heard: what => [`“${what.words}”`, "crew", what.answer],
};

/** Seconds without an analysed picture, from the third on: the camera or the analysis hangs. */
function silence() {
  const seconds = Math.floor((performance.now() - heard) / 1000);
  return state.phase === "live" && seconds >= 3 ? seconds : 0;
}

/** Is it going right? [colour, word, why] */
function verdict() {
  const status = state.status, all = steps(), done = all.filter(s => s.status === "COMPLETED").length;
  const count = `${done} of ${all.length} steps confirmed`, holds = status?.recovery?.events ?? 0;
  const order = holds ? `${holds} ${holds === 1 ? "hold" : "holds"} corrected` : "all in order";
  const last = kind => (state.events ?? []).findLast(e => e.kind === kind), wrong = last("out_of_sequence");
  if (!link) return ["bad", "No connection", "This page has lost the monitor and keeps trying"];
  if (state.phase === "loading") return ["idle", "Starting", "Loading the models"];
  if (state.phase === "error") return ["bad", "Fault", state.error ?? "Monitoring stopped"];
  if (status?.experiment_complete) return ["good", "Complete", `${count}, ${order}`];
  if (last("camera_lost")) return ["bad", "Camera lost", "Steps are no longer checked. Check the cable, then press Use camera"];
  if (state.phase === "ended") return ["warn", state.source && !state.stopped ? "Video ended" : "Stopped", `${count}. The experiment is not complete`];
  if (state.phase !== "live") return ["idle", "Connecting", ""];
  const few = silence() ? `No picture analysed for ${silence()} seconds` : status?.checking === false ? `Only ${state.rate} pictures a second` : "";
  if (few) return ["bad", "Not checking", `${few}. Close other programs or check the camera`];
  if (status?.recovery?.active) return ["bad", "Hold", `Step ${number(status.recovery.expected_step_id)} was left out. Go back to it`];
  if (wrong && state.clock - wrong.clock < 8) return ["warn", "Out of order", `An earlier step was done again. Step ${number(wrong.what)} comes next`];
  if (state.body && state.clock - crewSeen > 3) return ["warn", "No crew in view", `The camera has seen nobody for ${Math.round(state.clock - crewSeen)} seconds`];
  if (!status?.experiment_started) return ["idle", "Ready", `Waiting for step ${number(all[0]?.id)}`];
  return ["good", "Nominal", done ? `${count}, ${order}` : "Step 1 is under way"];
}

function health() {
  const status = state.status, live = state.phase === "live", rows = [["Elapsed", minutes(state.clock ?? 0), ""]], mic = state.mic;
  if (mic?.on) rows.push(["Microphone", ...(mic.problem ? ["Fault", "bad"] : mic.ready ? ["On", "good"] : ["Starting", ""])]);
  if (!live || !status) return rows;
  rows.push(["Recording", ...(status.recording_active ? ["On", "good"] : status.recording_wanted ? ["Failed", "bad"] : ["Off", "warn"])]);
  rows.push(["Stream", ...(!status.stream_target ? ["Off", ""] : status.streaming_active ? [status.stream_target, "good"] : ["Down", "bad"])]);
  rows.push(["Voice", ...{ on: ["On", "good"], off: ["Off", ""], unavailable: ["No speech on this machine", "bad"] }[status.voice] ?? ["", ""]]);
  const rate = silence() ? 0 : state.rate;
  rows.push(["Analysis", rate == null ? "" : `${rate.toFixed(rate < 10 ? 1 : 0)} per second`, silence() || status.checking === false ? "bad" : ""]);
  return rows;
}

/** How far the trunk is tilted against the payload camera's up, and to where; null when it cannot be told. */
function lean(p) {
  if (![5, 6, 11, 12].every(j => p.seen[j])) return null;
  const [x, y, z] = [0, 1, 2].map(i => p.joints[5][i] + p.joints[6][i] - p.joints[11][i] - p.joints[12][i]);
  const angle = Math.round(Math.atan2(Math.hypot(x, z), y) * 180 / Math.PI);
  if (angle < 10) return "upright";
  return `${angle}° ${Math.abs(x) > Math.abs(z) ? x > 0 ? "to the right" : "to the left" : z > 0 ? "toward camera" : "away from camera"}`;
}

function facts() {
  const people = state.people ?? [], lead = people[0], found = state.boxes ?? [], reading = state.reading, due = state.status?.current_step?.id;
  const rows = [["Recognised", reading?.step ? `${number(reading.step)} ${name(reading.step)}, ${Math.round(100 * reading.sure)}%` : "No step",
                 !reading?.step || reading.sure < .6 ? "" : reading.step === due ? "good" : ""]];
  rows.push(["Crew", !state.body ? "3D body is off" : people.length ? `${people.length} in view` : "Nobody in view", state.body && !people.length ? "warn" : ""]);
  if (lead) {
    const [left, right] = [lead.seen[9], lead.seen[10]], held = found.filter(b => b.hand).map(b => `${plain(b.label)}, ${b.hand} hand`);
    rows.push(["Hands", left && right ? "Both in view" : left ? "Left in view" : right ? "Right in view" : "Not in view", ""]);
    rows.push(["At hand", held.length ? capital(held.join("; ")) : "Nothing", ""]);
    rows.push(["Trunk", capital(lean(lead) ?? "not fully in view"), ""]);
  }
  rows.push(["Objects", capital(found.map(b => plain(b.label)).sort().join(", ") || "none in view"), ""]);
  return rows;
}

function write() {
  const status = state.status, now = status?.current_step, hold = status?.recovery?.active, all = steps(), live = state.phase === "live";
  const over = ["ended", "error"].includes(state.phase), [level, word, why] = verdict(), mic = state.mic ?? {};
  put($("title"), state.title || "Experiment monitor");
  document.title = `${word}: ${state.title || "Experiment monitor"}`;
  $("verdict").className = level;
  put($("verdict").firstElementChild, word);
  put($("verdict").lastElementChild, why);
  list($("health"), health(), ([key, value, colour]) => [node("div", [node("dt", key), node("dd", value, { className: colour })])]);
  put($("source"), state.source ?? (live ? "Live" : ""));
  put($("caption"), live && !silence() ? state.spoken ?? "" : "");       // without pictures it would be out of date
  put($("message"), shown || frames.length ? "" : state.phase === "loading" ? "Loading the models" : live ? "Waiting for the first picture" : state.phase === "error" ? "No picture" : "");
  $("open").disabled = $("camera").disabled = !link || state.phase === "loading";
  $("again").disabled = !link || state.phase === "loading";
  $("stop").disabled = !live;
  $("mic").disabled = !link;
  put($("mic"), mic.on ? "Turn off microphone" : "Turn on microphone");

  // the step
  $("now").className = `panel ${hold ? "bad" : ""}`;
  const next = status?.next_step;
  if (hold) {
    put($("count"), `Hold at step ${number(status.recovery.expected_step_id)} of ${status.protocol_length}`);
    put($("step"), now?.name ?? "");
    put($("what"), `Go back and do this step. The camera saw step ${number(status.recovery.observed_step_id)}, ${name(status.recovery.observed_step_id)}, too early.`);
  } else if (status && !now) {
    put($("count"), `${all.length} of ${all.length} steps`);
    put($("step"), "Experiment complete");
    put($("what"), "The log and the recording are under Past runs.");
  } else {
    put($("count"), now ? `Step ${now.number ?? now.id} of ${status.protocol_length}` : "");
    put($("step"), now?.name ?? "");
    put($("what"), now?.manual ? `The camera cannot check this step. Confirm it when the crew has done it${mic.ready ? `, or say: “Monitor, step ${now.number ?? now.id} is done”` : ""}.` : now?.voice_cue?.replace(/^Step \d+[:.] /, "") || "");
  }
  put($("next"), next && !hold ? `Next: ${next.name}` : "");
  $("ask").className = mic.problem ? "bad" : mic.speaking ? "good" : "";
  put($("ask"), !mic.on ? "" : mic.problem ?? (mic.speaking ? "Hearing you" : mic.ready && live && now ? "Say “Monitor”, then: help, what is next, what is wrong, or how far are we" : ""));
  $("answers").hidden = !(operator && live && now);
  $("confirm").hidden = !now?.manual;
  if ($("confirm").dataset.step !== String(now?.id)) { $("confirm").dataset.step = now?.id; $("confirm").disabled = false; }

  if (!live) list($("facts"), [], () => []);
  else if (performance.now() - factsAt > 300) {          // slow enough to read
    factsAt = performance.now();
    list($("facts"), facts(), ([key, value, colour]) => [node("dt", key), node("dd", value, { className: colour })]);
  }

  // the lists
  put($("progress"), all.length ? `${all.filter(s => s.status === "COMPLETED").length} of ${all.length}` : "");
  const rows = all.map(s => [s.id, s.number ?? s.id, s.name, s.status === "COMPLETED" ? "done" : s.id === now?.id && !over ? (hold ? "hold" : "due") : "",
                             s.status === "COMPLETED" ? minutes(state.done?.[s.id] ?? 0) : "", s.recovered]);
  const changed = list($("steps"), rows, ([id, n, text, kind, at, recovered]) => {
    const row = node("li", [node("b", String(n)), node("span", text), node("time", at)], { className: kind });
    row.title = kind === "done" ? `Confirmed at ${at}${recovered ? ", after a hold" : ""}` : "";
    if (kind === "due" || kind === "hold") row.setAttribute("aria-current", "step");
    if (recovered) row.classList.add("recovered");
    if (kind === "done" && live && state.clock - state.done?.[id] < 1) row.classList.add("new");
    return [row];
  });
  if (changed) $("steps").querySelector("[aria-current]")?.scrollIntoView({ block: "nearest" });
  rows.forEach(([id], i) => $("steps").children[i].style.setProperty("--sure", live && id === state.reading?.step ? state.reading.sure : 0));
  const told = (state.events ?? []).filter(e => TOLD[e.kind]).map(e => [e.clock, ...TOLD[e.kind](e.what)]);
  list($("log"), told.reverse(), ([clock, text, colour, more]) => [happened(clock, text, colour, more)]);
  put($("nobody"), live && !state.body ? "The 3D body could not be started. The monitor's own output says why." : live && !poses.at(-1)?.people.length ? "Nobody in view" : "");
}

// ── pages and buttons ────────────────────────────────────────────────────

const pages = setup({ current: () => ({ title: state.title, live: state.phase === "live" && !state.status?.experiment_complete, model: state.status?.model_banner }) });

function turnPage() {
  const wanted = operator ? location.hash.slice(1) : "";
  const page = wanted in pages ? wanted : "monitor";
  for (const main of document.querySelectorAll("main")) main.hidden = main.id !== page;
  for (const link of $("tabs").children) link.toggleAttribute("aria-current", link.hash === `#${page}`);
  pages[page]?.();
}
addEventListener("hashchange", turnPage);

$("again").onclick = () => { if (state.phase !== "live" || state.status?.experiment_complete || confirm("Start this experiment again from step 1?")) ask("/again"); };
$("stop").onclick = () => { if (state.status?.experiment_complete || confirm("Stop monitoring? The experiment is not complete.")) ask("/stop"); };
$("confirm").onclick = async e => { e.target.disabled = true; if (!await ask(`/confirm?step=${e.target.dataset.step}`)) e.target.disabled = false; };
$("repeat").onclick = () => ask("/repeat");
$("mic").onclick = () => ask(`/microphone?on=${state.mic?.on ? 0 : 1}`);
$("full").onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
document.addEventListener("fullscreenchange", () => put($("full"), document.fullscreenElement ? "Leave full screen" : "Full screen"));
$("views").onclick = e => { if (e.target.dataset.view) scene?.look(e.target.dataset.view); };

try {
  scene = new Scene($("model"), $("ink"), $("room"));
  fetch("/mesh").then(answer => answer.arrayBuffer()).then(bytes => scene.setMesh(bytes)).catch(error => console.warn("mesh", error));
} catch (error) {
  put($("nobody"), error.message);
}
requestAnimationFrame(draw);
setInterval(() => link && write(), 1000);                // silence must show, too
listen();
