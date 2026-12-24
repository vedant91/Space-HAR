// The timeline: the procedure as it was done and as it is planned, and below it what the camera recognised.
import { fit } from "/scene.js";
import { minutes } from "/ui.js";

const TEXT = "#e6eaee", DIM = "#98a4b0", LINE = "#323b45", GOOD = "#2f7d59", NOW = "#2f6db5", WARN = "#b07b1e", BAD = "#e5574f", SEEN = "#46586b";
const EDGE = 104, RULER = 24;

/** steps: {id, number, name, plan}, done: {id: time}, readings: [from, to, step, fits], marks: times of holds. All in seconds. */
export function drawTimeline(canvas, pen, { steps, done, readings, marks, clock, over }) {
  const { width, height } = fit(canvas, pen);
  if (!width || !height) return;
  const blocks = [];
  let at = 0;
  for (const step of steps) {
    if (done[step.id] !== undefined) {
      blocks.push([at, done[step.id], step, "done"]);
      at = done[step.id];
    } else if (over) break;
    else {
      const first = !blocks.some(b => b[3] !== "done"), end = first ? Math.max(clock, at + step.plan) : at + step.plan;
      blocks.push([at, end, step, first ? "now" : "plan"]);
      at = end;
    }
  }
  const end = Math.max(at, clock, 1), wide = width - EDGE - 16, x = t => EDGE + t / end * wide;
  const lane = (height - RULER - 14) / 2, high = Math.min(lane - 8, 34), tops = [RULER + 6 + (lane - high) / 2, RULER + 6 + lane + (lane - high) / 2];
  const font = getComputedStyle(canvas).fontFamily;
  pen.textBaseline = "middle";

  // the ruler
  const every = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600].find(s => s / end * wide > 64) ?? 7200;
  pen.font = `11px ${font}`;
  pen.textAlign = "center";
  for (let t = 0; t <= end; t += every) {
    pen.fillStyle = LINE; pen.fillRect(Math.round(x(t)), RULER, 1, height - RULER);
    pen.fillStyle = DIM; pen.fillText(minutes(t), x(t), RULER / 2 + 2);
  }
  pen.font = `12px ${font}`;
  pen.textAlign = "left";
  ["Procedure", "Camera sees"].forEach((name, i) => pen.fillText(name, 16, tops[i] + high / 2));

  const block = (from, to, top, colour, text, outline) => {
    const left = x(from) + 1, size = Math.max(x(to) - x(from) - 2, 2);
    pen.beginPath(); pen.roundRect(left, top, size, high, 2);
    if (outline) { pen.strokeStyle = "#55616d"; pen.lineWidth = 1; pen.setLineDash([3, 3]); pen.stroke(); pen.setLineDash([]); }
    else { pen.fillStyle = colour; pen.fill(); }
    pen.save(); pen.clip();
    pen.fillStyle = outline ? DIM : TEXT;
    const long = `${text[0]} ${text[1]}`, room = size - 12;
    if (pen.measureText(long).width <= room) pen.fillText(long, left + 6, top + high / 2);
    else if (pen.measureText(text[0]).width <= size - 4) pen.fillText(text[0], left + Math.min(6, (size - pen.measureText(text[0]).width) / 2), top + high / 2);
    pen.restore();
  };
  for (const [from, to, step, kind] of blocks) block(from, to, tops[0], kind === "done" ? GOOD : NOW, [String(step.number), step.name], kind === "plan");
  const names = Object.fromEntries(steps.map(s => [s.id, [String(s.number), s.name]]));
  for (const [from, to, step, fits] of readings) block(from, Math.max(to, from + .1), tops[1], fits ? SEEN : WARN, names[step] ?? ["", ""]);

  for (const t of marks) {                                // where the monitor raised the alarm
    pen.fillStyle = BAD;
    pen.fillRect(Math.round(x(t)) - 1, RULER, 2, height - RULER - 8);
    pen.beginPath(); pen.moveTo(x(t) - 6, RULER - 2); pen.lineTo(x(t) + 6, RULER - 2); pen.lineTo(x(t), RULER + 7); pen.fill();
  }
  if (!over) { pen.fillStyle = TEXT; pen.fillRect(Math.round(x(clock)), RULER - 4, 1.5, height - RULER - 4); }
}
