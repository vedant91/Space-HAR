// Small helpers for all pages of the monitor.

export const $ = id => document.getElementById(id);
export const put = (element, text) => { if (element.textContent !== text) element.textContent = text; };
export const minutes = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

/** An element with text or children. Properties that start with "on", and all others, are set as they are. */
export function node(tag, inside = "", props = {}) {
  const element = Object.assign(document.createElement(tag), props);
  element.append(...[inside].flat());
  return element;
}

/** A row of an event log. more: what the program answered. */
export const happened = (clock, text, colour, more) =>
  node("li", [node("time", minutes(clock)), node("span", text), ...more ? [node("small", more)] : []], { className: colour });

/** Rebuild a list only when its rows have changed. */
export function list(element, rows, make) {
  const key = JSON.stringify(rows);
  if (element.dataset.key === key) return false;
  element.dataset.key = key;
  element.replaceChildren(...rows.flatMap(make));
  return true;
}

let hide = 0;
export function notice(text, bad = false) {
  const box = $("notice");
  box.textContent = text;
  box.className = bad ? "bad" : "";
  box.hidden = !text;
  clearTimeout(hide);
  hide = setTimeout(() => { box.hidden = true; }, bad ? 9000 : 3500);
}

/** POST to the monitor. What it refuses is shown; the result says whether it was done. */
export async function ask(path, body) {
  try {
    const plain = body === undefined || body instanceof Blob;
    const answer = await fetch(path, { method: "POST", body: plain ? body : JSON.stringify(body), headers: { "Content-Type": "application/octet-stream" } });
    if (!answer.ok) notice(await answer.text(), true);
    return answer.ok;
  } catch {
    notice("The monitor does not answer. Check that it is still running.", true);
    return false;
  }
}
