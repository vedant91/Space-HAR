// The monitor page: takes in the stream of gui/monitor.py, keeps picture and body in step, and shows the procedure.
import { Space, camera } from "/space.js";

const $ = id => document.getElementById(id);
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const LEFT = "#4fd0ff", RIGHT = "#ffa245", MIDDLE = "#f2f6ff";
const LINKS = [[5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [5, 7], [7, 9], [6, 8], [8, 10]];
const FINGERS = [0, 1, 2, 3, 4].flatMap(f => [[0, 4 * f + 1], [4 * f + 1, 4 * f + 2], [4 * f + 2, 4 * f + 3], [4 * f + 3, 4 * f + 4]]);
const BOX = { red_box: ["Red box", "#ff6a58"], yellow_box: ["Yellow box", "#ffd75a"], main_box: ["Main box", "#a9ccff"] };
const plain = label => BOX[label]?.[0] ?? (label[0].toUpperCase() + label.slice(1)).replaceAll("_", " ");

let state = { phase: "connecting" }, run = null, operator = false, shareUrl = null, link = false;
let frames = [], poses = [], boxes = [];        // each in order of `t`, seconds of the video or of the camera's clock
let play = null, pace = 1, arrived = 0, shown = null;

// ── the stream ───────────────────────────────────────────────────────────

async function listen() {
  for (;;) {
    try {
      const me = await (await fetch("/me")).json();
      operator = me.operator;
      shareUrl = me.share;
      $("controls").hidden = !operator;
      await receive((await fetch("/live")).body.getReader());
    } catch (error) {
      console.warn("stream", error);
    }
    link = false;
    write();
    await new Promise(done => setTimeout(done, 1000));
  }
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
      if (have[4] === 1) picture(body);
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
  play = null; pace = 1;
}

function news(next) {
  if (next.run !== run) { forget(); run = next.run; }
  state = next;
  if (state.people) {                                    // also after the end, for a page opened then
    const now = performance.now(), last = poses.at(-1), boxed = boxes.at(-1);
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

const mix = (a, b, k) => a.map((v, i) => v + k * (b[i] - v));

/** The entries of a list on both sides of t, and how far t is on the way between them. */
function around(list, t) {
  const j = list.findIndex(e => e.t >= t);
  if (j < 0) return [list.at(-1), list.at(-1), 0];
  if (j === 0) return [list[0], list[0], 0];
  return [list[j - 1], list[j], (t - list[j - 1].t) / (list[j].t - list[j - 1].t)];
}

function peopleAt(t) {
  if (!poses.length) return [];
  const [a, b, k] = around(poses, t);
  if (state.phase === "live" && Math.abs((k > .5 ? b : a).t - t) > .6) return [];
  return b.people.map(p => {
    const q = a.people.find(o => o.id === p.id && o.outfit === p.outfit);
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
  return b.boxes.map(o => { const q = a.boxes.find(e => e.label === o.label); return q ? { ...o, box: mix(q.box, o.box, k) } : o; });
}

// ── the view of the body ─────────────────────────────────────────────────

const view = { yaw: -.42, pitch: .10, zoom: 1, held: false, target: null, reach: 1, since: 0 };

function aim(people, room, dt, now) {
  const p = people[0];
  if (p) {
    // Look at what the camera sees of this person; guessed limbs count for little.
    const seen = p.joints.filter((_, j) => j < 17 && p.seen[j]), all = seen.length >= 4 ? seen : p.joints;
    const lo = [0, 1, 2].map(i => Math.min(...all.map(j => j[i]))), hi = [0, 1, 2].map(i => Math.max(...all.map(j => j[i])));
    const centre = lo.map((v, i) => (v + hi[i]) / 2), reach = Math.max(.62, .5 * Math.hypot(...hi.map((v, i) => v - lo[i])) + .17);
    const k = view.target && now - view.since < 3000 ? 1 - Math.exp(-dt / .7) : 1;
    view.target = view.target ? mix(view.target, centre, k) : centre;
    view.reach += k * (reach - view.reach);
    view.since = now;
  }
  const sway = view.held || still ? 0 : .34 * Math.sin(now / 5200), fov = .5;
  const distance = view.reach / Math.sin(fov / 2) / Math.min(1, room.width / room.height * 1.08) / view.zoom;
  return camera({ target: view.target ?? [0, 0, 0], yaw: view.yaw + sway, pitch: view.pitch, distance, room, width: innerWidth, height: innerHeight, fov });
}

function steer(element) {
  let from = null;
  element.addEventListener("pointerdown", e => { from = [e.clientX, e.clientY]; element.setPointerCapture(e.pointerId); });
  element.addEventListener("pointerup", () => { from = null; });
  element.addEventListener("pointercancel", () => { from = null; });
  element.addEventListener("pointermove", e => {
    if (!from) return;
    if (!view.held) { view.yaw += still ? 0 : .34 * Math.sin(performance.now() / 5200); view.held = true; }
    view.yaw -= (e.clientX - from[0]) * .008;
    view.pitch = Math.min(Math.max(view.pitch + (e.clientY - from[1]) * .006, -1.4), 1.4);
    from = [e.clientX, e.clientY];
  });
  element.addEventListener("wheel", e => { e.preventDefault(); view.zoom = Math.min(Math.max(view.zoom * Math.exp(-e.deltaY * .0012), .5), 4); }, { passive: false });
  element.addEventListener("dblclick", () => Object.assign(view, { yaw: -.42, pitch: .10, zoom: 1, held: false }));
}

// ── lines and names over the pictures ────────────────────────────────────

const pen = $("marks").getContext("2d");

function lines(points, seen, thick, links = LINKS) {
  pen.lineCap = "round";
  const side = (a, b) => a % 2 !== b % 2 ? MIDDLE : a % 2 ? LEFT : RIGHT;
  for (const under of [true, false])
    for (const [a, b] of links) {
      if (!seen[a] || !seen[b]) continue;
      pen.strokeStyle = under ? "rgb(0 8 24 / .7)" : side(a, b);
      pen.lineWidth = under ? thick + 2.5 : thick;
      pen.beginPath(); pen.moveTo(...points[a]); pen.lineTo(...points[b]); pen.stroke();
    }
  for (let j = 5; j < 17; j++) {
    if (!seen[j]) continue;
    pen.fillStyle = "#fff"; pen.strokeStyle = "rgb(0 8 24 / .7)"; pen.lineWidth = 1.5;
    pen.beginPath(); pen.arc(...points[j], thick * .95, 0, 7); pen.fill(); pen.stroke();
  }
}

function markPicture(rect, size, people, boxes, bones) {
  const k = rect.width / size[0], at = p => [rect.x + p[0] * k, rect.y + p[1] * k];
  pen.save();
  pen.beginPath(); pen.roundRect(rect.x, rect.y, rect.width, rect.height, 14); pen.clip();
  for (const p of bones ? people : []) {
    const flat = p.joints.map(j => at([j[0] * p.unit + size[0] / 2, size[1] / 2 - j[1] * p.unit]));
    lines(flat, p.seen, Math.max(2.2, p.unit * k * .012));
    p.hands.forEach((hand, i) => {
      if (!hand) return;
      pen.strokeStyle = i ? RIGHT : LEFT; pen.lineWidth = 1.6;
      pen.beginPath();
      for (const [a, b] of FINGERS) if (hand[a][2] > .15 && hand[b][2] > .15) { pen.moveTo(...at(hand[a])); pen.lineTo(...at(hand[b])); }
      pen.stroke();
    });
  }
  pen.font = `600 13px ${getComputedStyle(document.body).fontFamily}`;
  for (const { label, box, alpha } of boxes) {
    const [x, y] = at(box), [x1, y1] = at(box.slice(2)), name = plain(label), colour = BOX[label]?.[1] ?? "#cfe0ff";
    const c = Math.min(16, (x1 - x) / 3, (y1 - y) / 3);
    pen.globalAlpha = alpha; pen.strokeStyle = colour; pen.lineWidth = 2;
    pen.beginPath();                                     // corners only: the box itself stays in view
    for (const [cx, cy, sx, sy] of [[x, y, 1, 1], [x1, y, -1, 1], [x, y1, 1, -1], [x1, y1, -1, -1]]) { pen.moveTo(cx + sx * c, cy); pen.lineTo(cx, cy); pen.lineTo(cx, cy + sy * c); }
    pen.stroke();
    const wide = pen.measureText(name).width + 12, ty = Math.max(y - 22, rect.y + 2), tx = label === "main_box" ? x1 - wide : x;
    pen.fillStyle = "rgb(0 8 24 / .72)"; pen.fillRect(tx, ty, wide, 20);
    pen.fillStyle = colour; pen.fillText(name, tx + 6, ty + 14.5);
    pen.globalAlpha = 1;
  }
  pen.restore();
}

function markBody(cam, people) {
  for (const p of people) {
    pen.globalAlpha = .28;                               // guessed joints
    lines(p.joints.map(cam.project), Array(17).fill(true), 3);
    pen.globalAlpha = 1;
    lines(p.joints.map(cam.project), p.seen, 4);
  }
}

// ── words ────────────────────────────────────────────────────────────────

const put = (element, text) => { if (element.textContent !== text) element.textContent = text; };
const minutes = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const steps = () => state.status?.steps ?? state.steps ?? [];
const number = id => steps().find(s => s.id === id)?.number ?? id;

function list(element, rows, make) {
  const key = JSON.stringify(rows);
  if (element.dataset.key === key) return;
  element.dataset.key = key;
  element.replaceChildren(...rows.flatMap(make));
}
const node = (tag, text, name = "") => Object.assign(document.createElement(tag), { textContent: text, className: name });

const TOLD = {
  step_complete: e => [`Step ${number(e.id)} done${e.seconds ? `, ${e.seconds.toFixed(1)} s` : ""}`, "good"],
  step_skipped: e => [`Step ${number(e)} was left out`, "bad"],
  out_of_sequence: e => [`Out of order, step ${number(e)} comes first`, "bad"],
  step_recovered: e => [`Step ${number(e)} caught up`, "good"],
  experiment_complete: () => ["All steps done", "good"],
  uncertain: e => [`Unsure near step ${number(e.expected_step_id)}, please check`, "bad"],
  stopped: () => ["Monitoring stopped", "bad"],
};

function write() {
  const status = state.status, now = status?.current_step, next = status?.next_step, hold = status?.recovery?.active, total = status?.protocol_length ?? steps().length;
  const live = state.phase === "live", over = ["ended", "error"].includes(state.phase);
  put($("title"), state.title || "Experiment monitor");
  document.title = state.title || "Experiment monitor";
  put($("clock"), minutes(status?.elapsed_sec ?? 0));
  put($("message"), !link ? "Connecting to the monitor" : state.phase === "loading" ? "Loading the models"
    : state.phase === "ended" ? "The video has ended" : state.phase === "error" ? state.error ?? "Monitoring stopped" : !frames.length && !shown ? "Waiting for the first picture" : "");
  for (const id of ["again", "open", "camera"]) $(id).disabled = !link || state.phase === "loading";
  $("again").hidden = !state.source;

  const health = [];
  if (!link) health.push(["Not connected", "bad"]);
  else if (live) {
    health.push(status?.recording_active ? ["Recording", "good"] : ["Not recording", ""]);
    if (status?.stream_target) health.push(status.streaming_active ? [`Streaming to ${status.stream_target}`, "good"] : ["Network stream is down", "bad"]);
    if (state.rate) health.push([`${state.rate.toFixed(0)} readings a second`, ""]);
  }
  if (shareUrl) health.push([`Watch at ${shareUrl.replace(/^http:\/\/|\/$/g, "")}`, ""]);
  list($("health"), health, ([text, name]) => node("li", text, name));

  // the step
  const box = $("now");
  box.className = hold ? "hold" : status && !now ? "done" : "";
  if (hold) {
    put($("count"), "Hold");
    put($("step"), `Go back to step ${number(status.recovery.expected_step_id)}`);
    put($("what"), `${now?.name ?? ""} is not done yet. The monitor sees step ${number(status.recovery.observed_step_id)}.`);
  } else if (status && !now) {
    put($("count"), `${total} of ${total} steps`);
    put($("step"), "Procedure complete");
    put($("what"), "");
  } else if (now) {
    put($("count"), `Step ${now.number ?? now.id} of ${total}`);
    put($("step"), now.name);
    put($("what"), state.spoken || now.description || "");
  } else {
    put($("count"), "");
    put($("step"), "");
    put($("what"), "");
  }
  $("confirm").hidden = !(operator && live && now?.manual);
  if ($("confirm").dataset.step !== String(now?.id)) { $("confirm").dataset.step = now?.id; $("confirm").disabled = false; }

  // what the camera sees
  const facts = [], lead = state.people?.[0];
  if (live) {
    facts.push(["Person", !state.body ? "3D body is off" : !lead ? "nobody found" : lead.outfit === "suit" ? "in a spacesuit" : "in crew clothes"]);
    if (lead) facts.push(["Hands", lead.seen[9] && lead.seen[10] ? "both in view" : lead.seen[9] ? "left in view" : lead.seen[10] ? "right in view" : "not in view"]);
    const seen = (state.boxes ?? []).map(b => plain(b.label).toLowerCase() + (state.held?.[b.label] ? ` at the ${state.held[b.label]} hand` : ""));
    facts.push(["In view", seen.sort().join(", ") || "no boxes"]);
    if (state.reading?.step) facts.push(["Looks like", `step ${number(state.reading.step)}, ${Math.round(100 * state.reading.sure)}% sure`]);
    if (next) facts.push(["Next", next.name]);
  }
  list($("facts"), facts, ([k, v]) => [node("dt", k), node("dd", v)]);
  const told = (state.events ?? []).filter(e => TOLD[e.kind]).map(e => [e.at, ...TOLD[e.kind](e.what)]);
  list($("log"), told.filter((e, i) => e[1] !== told[i + 1]?.[1]).slice(-6).reverse(), ([at, text, name]) => {
    const row = node("li", "", name);
    row.append(node("time", at), node("span", text));
    return [row];
  });
  put($("nobody"), live && state.body && !lead && !poses.at(-1)?.people.length ? "Looking for a person" : live && !state.body ? "The 3D body could not be started. The log of the monitor says why." : "");

  list($("steps"), steps().map(s => [s.id, s.number ?? s.id, s.name, s.status, s.id === now?.id && !over]), ([, n, name, status, current]) => {
    const row = node("li", "", current ? `${status} now` : status);
    row.append(node("b", n), node("span", status === "SKIPPED" ? `${name}, left out` : name));
    if (current) row.setAttribute("aria-current", "step");
    return [row];
  });
  arrange();
}

// ── the horizon ──────────────────────────────────────────────────────────

const limb = { x: 0, y: 0, r: 1 };
let sun = null;
const sunGoal = { x: 0, all: 0 };

function arrange() {
  const w = innerWidth, h = innerHeight, room = $("steps").getBoundingClientRect(), rows = [...$("steps").children];
  const drop = Math.min(w * .036, room.height * .4);
  limb.r = (w * w / 4 + drop * drop) / (2 * drop);
  limb.x = w / 2;
  limb.y = room.y + 14 + limb.r;
  const each = (w - 2 * Math.min(60, w * .04)) / Math.max(rows.length, 1), current = rows.findIndex(r => r.classList.contains("now"));
  $("steps").classList.toggle("many", each < 92);
  $("steps").style.setProperty("--room", `${each}px`);
  const x = i => w / 2 + (i - (rows.length - 1) / 2) * each;
  rows.forEach((row, i) => {
    row.style.left = `${x(i)}px`;
    row.style.top = `${limb.y - Math.sqrt(limb.r ** 2 - (x(i) - limb.x) ** 2) - room.y}px`;
  });
  sunGoal.all = rows.length && state.status && current < 0 && state.status.experiment_complete ? 1 : 0;
  sunGoal.x = current >= 0 ? x(current) : sunGoal.all ? w * 1.2 : sunGoal.x || x(0) || 0;
}

// ── drawing ──────────────────────────────────────────────────────────────

let space, before = performance.now();

function draw(now) {
  requestAnimationFrame(draw);
  if (now - before < 12) return;                         // no more than about 60 a second
  const dt = Math.min((now - before) / 1000, .1), dpr = Math.min(devicePixelRatio || 1, 2);
  before = now;
  advance(now, dt);
  sun = sun === null || still ? sunGoal.x : sun + (sunGoal.x - sun) * (1 - Math.exp(-dt / .9));
  space.begin(innerWidth, innerHeight, dpr, limb, sun, sunGoal.all, now, still);
  const ink = $("marks");
  if (ink.width !== space.canvas.width || ink.height !== space.canvas.height) { ink.width = space.canvas.width; ink.height = space.canvas.height; }
  pen.setTransform(dpr, 0, 0, dpr, 0, 0);
  pen.clearRect(0, 0, innerWidth, innerHeight);

  const picture = play === null ? null : pictureAt(play), rect = $("video").getBoundingClientRect(), size = state.size ?? [1280, 720];
  const layer = document.querySelector("[name=layer]:checked").value, corner = innerWidth < innerHeight ? 0 : 14;
  const people = picture ? peopleAt(picture.t) : [], found = picture ? boxesAt(picture.t) : [];
  const room = $("body").getBoundingClientRect(), smooth = peopleAt(play ?? 0);
  if (smooth.length) {                                   // before the picture, which stays free of it
    const cam = aim(smooth, room, dt, now);
    space.scene(smooth, cam, layer === "skeleton", Math.max(-1, Math.min(1, (sun - room.x - room.width / 2) / (room.width / 2))));
    if (layer === "skeleton") markBody(cam, smooth);
  }
  if (picture) {
    space.video(picture.bitmap, rect, corner);
    if (layer !== "skeleton") space.over(people, rect, size, found.filter(b => b.label !== "main_box").map(b => b.box));
    markPicture(rect, size, people, found, layer !== "body");
  }
}

// ── buttons ──────────────────────────────────────────────────────────────

async function ask(path, body) {
  try {
    const answer = await fetch(path, { method: "POST", body, headers: { "Content-Type": "application/octet-stream" } });
    if (!answer.ok) alert(await answer.text());
    return answer.ok;
  } catch {
    alert("The monitor does not answer. Is it still running?");
    return false;
  }
}

$("again").onclick = () => ask("/again");
$("camera").onclick = () => ask("/camera");
$("open").onclick = () => $("file").click();
$("file").onchange = async e => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  put($("open"), "Opening");
  await ask(`/open?name=${encodeURIComponent(file.name)}`, file);
  put($("open"), "Open video");
};
$("confirm").onclick = async e => { e.target.disabled = true; if (!await ask(`/confirm?step=${e.target.dataset.step}`)) e.target.disabled = false; };
$("full").onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
document.addEventListener("fullscreenchange", () => put($("full"), document.fullscreenElement ? "Leave full screen" : "Full screen"));
addEventListener("resize", arrange);
steer($("body"));

try {
  space = new Space($("space"));
  requestAnimationFrame(draw);
} catch (error) {
  put($("nobody"), error.message);
}
for (const outfit of ["crew", "suit"])
  fetch(`/mesh/${outfit}`).then(r => r.arrayBuffer()).then(bytes => space?.addMesh(outfit, bytes));
listen();
