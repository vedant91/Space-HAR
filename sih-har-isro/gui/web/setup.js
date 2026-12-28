// The pages beside the monitor: choose and write experiments, read past runs, change settings.
import { $, ask, happened, list, minutes, node, notice, put } from "/ui.js";

let data = null, chosen = "", current = () => ({});
let spoken = null, saves;                                 // the experiment somebody is speaking, and the number of the last one saved that way

async function load() {
  try {
    data = await (await fetch("/setup")).json();
    return true;
  } catch {
    notice("The monitor does not answer. Check that it is still running.", true);
    return false;
  }
}

const button = (text, onclick, props = {}) => node("button", text, { type: "button", onclick, ...props });
const steps = n => `${n} ${n === 1 ? "step" : "steps"}`;

// ── experiments ──────────────────────────────────────────────────────────

async function experiments() {
  if (!await load()) return;
  const running = data.experiments.find(e => e.name === current().title);
  if (!data.experiments.some(e => e.file === chosen)) chosen = running?.file ?? "";
  // instructions the camera can check, offered while writing a step
  list($("known"), data.experiments[0].steps.map(s => s.name), text => [node("option", "", { value: text })]);
  choice();
  describe();
}

function choice() {
  $("choice").replaceChildren(...data.experiments.map(e => {
    const row = button([node("b", e.name), node("span", e.problem ? "Cannot start" : steps(e.steps.length), { className: e.problem ? "warn" : "" })],
                       () => { chosen = e.file; choice(); describe(); }, { disabled: Boolean(spoken) });
    row.setAttribute("aria-pressed", String(e.file === chosen));
    return node("li", row);
  }));
}

const maySwitch = name => !current().live || confirm(`Stop the running experiment and start ${name}?`);
const show = async (path, body) => { if (await ask(path, body)) location.hash = "#monitor"; };

/** `of`: "experiment=…&" for a chosen experiment, "" for the one that is running. */
const useCamera = (name, of) => { if (maySwitch(name)) void show(`/camera?${of}`); };  // not awaited: ask() reports its own errors

function useVideo(name, of) {
  const file = $("file");
  file.onchange = () => {
    const video = file.files[0];
    file.value = "";
    if (!video || !maySwitch(name)) return;
    notice(`Opening ${video.name}`);
    void show(`/open?name=${encodeURIComponent(video.name)}&${of}`, video);
  };
  file.click();
}

function describe() {
  const e = data.experiments.find(e => e.file === chosen);
  const of = `experiment=${encodeURIComponent(e.file)}&`;
  const parts = [node("header", [node("h2", e.name), ...e.editable ? [button("Edit", () => edit(e))] : []])];
  if (e.problem) parts.push(node("p", e.problem, { className: "warn" }));
  else {
    parts.push(node("div", [
      button(`Start with camera ${data.settings.camera}`, () => useCamera(e.name, of), { className: "main" }),
      button("Start with a video file", () => useVideo(e.name, of)),
    ], { className: "actions" }));
  }
  if (e.steps.length) parts.push(node("ol", e.steps.map(step), { className: "rows steps" }));
  $("chosen").replaceChildren(...parts);
}

const who = crew => node("em", crew ? "Crew confirms" : "Camera confirms", { className: crew ? "crew" : "" });
const step = (s, i) => node("li", [node("b", String(i + 1)), node("span", s.name), who(s.crew), ...s.help ? [node("small", `Help: ${s.help}`)] : []]);

/** Load what was saved under this name and show it. */
async function saved(name) {
  await load();
  chosen = data.experiments.find(x => x.name === name)?.file ?? "";
  choice();
  describe();
  notice(`Saved ${name}`);
}

/** The form for an experiment. e: null, or a draft with name, steps and, if it was saved before, its file. */
function edit(e) {
  const rows = node("ol", [], { className: "rows steps" }), title = node("input", "", { value: e?.name ?? "", maxLength: 80, required: true, id: "new-name" });
  const lines = () => [...rows.children].map(row => [...row.querySelectorAll("input")]);          // each a step and its help
  const filled = () => lines().filter(([text]) => text.value.trim());
  const draft = () => ({ name: title.value.trim(), steps: filled().map(([text]) => text.value.trim()), help: filled().map(([, help]) => help.value.trim()), file: e?.file });
  let asked = 0;

  async function check() {                                // which steps can the camera confirm?
    const mine = ++asked, sent = filled().map(([text]) => text);
    const query = sent.map(text => `step=${encodeURIComponent(text.value)}`).join("&");
    // No answer shows nothing: an empty list would claim that the camera confirms every step.
    const found = sent.length ? await fetch(`/draft?${query}`).then(answer => answer.json()).catch(error => console.warn("draft", error)) : [];
    if (mine !== asked) return;
    for (const [text, help] of lines()) {
      const known = found?.[sent.indexOf(text)];
      text.parentElement.querySelector("em").replaceWith(known ? who(known.crew) : node("em"));
      help.placeholder = known?.help ?? "Help, said when the crew asks for it (optional)";
    }
  }
  function count() {
    [...rows.children].forEach((row, i, all) => {
      row.firstElementChild.textContent = i + 1;
      row.querySelectorAll("input").forEach((input, k) => input.setAttribute("aria-label", `${k ? "Help for step" : "Step"} ${i + 1}`));
      const [up, down] = row.querySelectorAll("button");
      up.disabled = i === 0;
      down.disabled = i === all.length - 1;
    });
    void check();
  }
  function add({ name = "", help = "" } = {}) {
    const input = node("input", "", { value: name, maxLength: 160 });
    input.setAttribute("list", "known");
    input.oninput = check;
    const act = (text, what) => button(text, () => { what(); count(); });
    const row = node("li", [node("b"), input, node("em"),
      act("Up", () => row.previousElementSibling.before(row)), act("Down", () => row.nextElementSibling.after(row)), act("Remove", () => row.remove()),
      node("input", "", { value: help, maxLength: 300, className: "help" })]);
    rows.append(row);
    return input;
  }

  (e?.steps.length ? e.steps : [{}, {}, {}]).forEach(add);
  const speak = button("Speak the steps", async () => {
    if (current().live && !confirm("Stop the running experiment and speak a new one?")) return;
    speak.disabled = true;                                // a run takes a moment to end
    await ask("/dictation", draft());
    speak.disabled = false;
  });
  const form = node("form", [
    node("header", node("h2", e?.file ? "Edit experiment" : "New experiment")),
    node("p", [node("label", "Name", { htmlFor: "new-name" }), title], { className: "field" }),
    node("p", "Write one action per step, in the order the crew does them. Steps the camera knows are offered while you type; all others wait for the crew to confirm them."),
    rows,
    node("div", [button("Add step", () => { add().focus(); count(); }), speak, node("button", "Save experiment", { className: "main" }), button("Cancel", describe)], { className: "actions" }),
  ], { autocomplete: "off" });
  form.onsubmit = async event => {
    event.preventDefault();
    const written = draft();
    if (await ask("/experiment", written)) await saved(written.name);
  };
  $("chosen").replaceChildren(form);
  count();
  title.focus();
}
$("new").onclick = () => { if (data) edit(null); };
$("enough").onclick = () => ask("/dictation?end=1");

/** The monitor's state: shows what somebody is speaking. The end of that leaves the form with it, or what was saved. */
export function dictated({ dictation = null, saved: last, mic }) {
  const before = spoken, isNew = saves !== undefined && last && last.n !== saves;
  saves = last?.n ?? 0;
  spoken = dictation;
  if (Boolean(before) !== Boolean(spoken)) {
    $("spoken").hidden = !spoken;
    $("chosen").hidden = $("new").disabled = Boolean(spoken);
    if (data) choice();
  }
  if (spoken) {
    $("ears").className = mic.problem ? "bad" : mic.ready ? "good" : "";
    put($("ears"), mic.problem ?? (mic.speaking ? "Hearing you" : mic.ready ? "Listening" : "The microphone is starting"));
    put($("sentence"), spoken.heard ? `“${spoken.heard}”` : "");
    put($("reply"), spoken.answer);
    put($("spoken-name"), spoken.name || "No name yet");
    if (list($("spoken-steps"), spoken.steps, (s, i) => [step(s, i)])) $("spoken-steps").lastElementChild?.scrollIntoView({ block: "nearest" });
  } else if (data && isNew) void saved(last.name);       // without data nobody has opened that page
  else if (data && before) edit(before);
}

// ── past runs ────────────────────────────────────────────────────────────

const OUTCOME = { SUCCESS: ["Complete", "good"], RECOVERED: ["Complete after a hold", "good"], PARTIAL: ["Steps left out", "warn"], INCOMPLETE: ["Not completed", "warn"] };
const outcome = run => OUTCOME[run.outcome] ?? ["No end recorded", ""];       // still running, or the machine went off
const day = text => new Date(text).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

async function runs() {
  let past;
  try { past = await (await fetch("/runs")).json(); } catch { return notice("The past runs could not be read.", true); }
  $("no-runs").hidden = past.length > 0;
  const show = run => {
    for (const row of $("past").children) row.toggleAttribute("aria-current", row.dataset.run === run.run);
    detail(run);
  };
  $("past").replaceChildren(...past.map(run => {
    const [text, colour] = outcome(run), open = button(day(run.began), () => show(run));
    const row = node("tr", [node("td", open), ...[run.experiment, run.source, `${run.steps.length} of ${run.total}`, String(run.holds.length), minutes(run.seconds)].map(v => node("td", v)),
                            node("td", text, { className: colour })], { onclick: () => show(run) });
    row.dataset.run = run.run;
    return row;
  }));
  if (past.length) show(past[0]); else $("run").replaceChildren();
}

function detail(run) {
  const link = (text, kind, name) => node("a", text, { href: `/${kind}?name=${encodeURIComponent(name)}`, download: name });
  const events = [
    ...run.steps.map(s => [s.at, `Step ${s.name} confirmed${s.status === "MANUAL" ? " by the crew" : `, ${Math.round(100 * s.sure)}% sure`}`, "good"]),
    ...run.holds.map(h => [h.at, h.kind === "step_skipped" ? `Hold: step ${h.expected} was left out, step ${h.observed} was seen` : `Out of order: step ${h.observed} was done again`, "bad"]),
    ...run.alerts.map(a => [a.at, a.text, "warn"]),
    ...run.asked.map(a => [a.at, `“${a.words}”`, "crew", a.answer]),
  ].sort((a, b) => a[0] - b[0]);
  $("run").replaceChildren(
    node("header", node("h2", run.experiment)),
    node("p", `${day(run.began)}, ${run.source}. ${outcome(run)[0]}, ${run.steps.length} of ${run.total} steps.`),
    node("div", [link("Log as text", "log", `${run.run}.txt`), link("Log as data", "log", `${run.run}.jsonl`),
                 ...run.recordings.map((file, i) => link(i ? `Recording ${i + 1}` : "Recording", "recording", file))], { className: "actions" }),
    node("ol", events.map(event => happened(...event)), { className: "log" }));
}

// ── settings ─────────────────────────────────────────────────────────────

const FIELDS = [
  ["Voice guidance", [["voice", "Speak instructions and alarms", "switch"], ["reminder_seconds", "Repeat an open step after", "number", "seconds. 0 never repeats"]]],
  ["Recording", [["recording", "Record every run on this machine", "switch"]]],
  ["Video stream", [["streaming", "Send the video to another machine", "switch"], ["stream_host", "Address", "text", "IPv4 address of the receiver"], ["stream_port", "Port", "number"]]],
  ["Camera", [["camera", "Camera number", "number", "0 is the first camera. Used from the next start"]]],
];

async function settings() {
  if (!await load()) return;
  const inputs = {};
  const field = ([key, label, kind, hint]) => {
    const value = data.settings[key], id = `set-${key}`;
    inputs[key] = node("input", "", kind === "switch" ? { type: "checkbox", checked: value, id } : { type: kind, value, id, ...kind === "number" ? { min: 0, step: 1 } : {} });
    if (kind === "switch") inputs[key].setAttribute("role", "switch");
    return node("p", [node("label", label, { htmlFor: id }), inputs[key], ...hint ? [node("small", hint)] : []], { className: "field" });
  };
  $("form").replaceChildren(node("header", [node("h2", "Settings"), node("button", "Save settings", { className: "main" })]),
    ...FIELDS.map(([name, fields]) => node("fieldset", [node("legend", name), ...fields.map(field)])));
  $("form").onsubmit = async event => {
    event.preventDefault();
    const now = Object.fromEntries(Object.entries(inputs).map(([key, i]) => [key, i.type === "checkbox" ? i.checked : i.type === "number" ? Math.round(Number(i.value)) : i.value.trim()]));
    const changed = Object.fromEntries(Object.entries(now).filter(([key, value]) => value !== data.settings[key]));
    if (!Object.keys(changed).length) return notice("Nothing has changed");
    if (await ask("/settings", changed)) { notice("Settings saved. They apply from now on"); await settings(); }
  };
  const { machine: m, settings: s } = data;
  list($("about"), [
    ["Free space", `${(m.free / 1e9).toFixed(0)} GB`], ["Recordings", m.recordings], ["Logs", m.logs],
    ["Step model", current().model || "Loaded with the first run"],
    ["Video stream", m.ffmpeg ? `The receiver opens it with: ffplay udp://@:${s.stream_port}` : "Not possible here: ffmpeg is not installed"],
    ["Other viewers", m.share ? `Can watch at ${m.share}` : "None. Start the monitor with --share to let this network watch"],
    ["Microphone", m.microphone ?? "Not in use"],
    ["Internet", "Not used. Everything runs on this machine"],
  ], ([key, value]) => [node("dt", key), node("dd", value)]);
}

/** Returns what to do when one of these pages is opened. */
export function setup(monitor) {
  current = monitor.current;
  $("open").onclick = () => useVideo(current().title, "");
  $("camera").onclick = () => useCamera(current().title, "");
  return { experiments, runs, settings };
}
