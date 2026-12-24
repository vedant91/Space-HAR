// The 3D view: a plain body per person, its skeleton, the payload boxes and a reference grid. WebGL 2, no library.
//
// Everything stands in the axes of the payload camera, which is fixed to the rack: x right, y up, z toward the camera,
// in metres. There is no floor, because in orbit there is none; the grid is the plane behind the crew.

const BONES = 24, FOV = .5, HOME = { yaw: -.5, pitch: .12 };
export const LEFT = "#58a6f0", RIGHT = "#f0a04b", MIDDLE = "#e6eaee", UNDER = "rgb(12 15 19 / .75)";
export const COLOURS = { red_box: "#e5574f", yellow_box: "#e8c14a", white_box: "#e6eaee", main_box: "#9fb4c9" };
const LINKS = [[5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [5, 7], [7, 9], [6, 8], [8, 10]];

const BODY_V = `#version 300 es
layout(location = 0) in vec3 place; layout(location = 1) in vec3 normal; layout(location = 2) in vec4 weight; layout(location = 3) in float weight5;
layout(location = 4) in uvec4 bone; layout(location = 5) in uint bone5;
uniform vec4 bones[${3 * BONES}]; uniform vec3 turns[${3 * BONES}]; uniform float firm[${BONES}]; uniform mat4 view;
out vec3 N, P; out float sure;
void main() {
  P = vec3(0); N = vec3(0); sure = 0.;
  for (int i = 0; i < 5; i++) {
    int b = 3 * int(i < 4 ? bone[i] : bone5); float w = i < 4 ? weight[i] : weight5;
    P += w * vec3(dot(bones[b], vec4(place, 1)), dot(bones[b + 1], vec4(place, 1)), dot(bones[b + 2], vec4(place, 1)));
    N += w * vec3(dot(turns[b], normal), dot(turns[b + 1], normal), dot(turns[b + 2], normal));
    sure += w * firm[b / 3];
  }
  gl_Position = view * vec4(P, 1);
}`;

const BODY_F = `#version 300 es
precision highp float;
in vec3 N, P; in float sure;
uniform vec3 eye, lamp; uniform bool guessed;
out vec4 colour;
void main() {
  vec3 n = normalize(N), v = normalize(eye - P);
  float facing = abs(dot(n, v));
  if (guessed) {                                  // parts the camera does not see: an outline you can look through
    if (sure >= .5) discard;
    colour = vec4(vec3(.55, .64, .74), 1) * (.06 + .5 * pow(1. - facing, 2.5));
    return;
  }
  if (sure < .5) discard;
  vec3 base = gl_FrontFacing ? vec3(.10, .12, .14) : vec3(.40, .44, .48);          // the inside, where the seen part ends
  float light = max(dot(n, lamp), 0.), sky = .5 + .5 * n.y;
  vec3 c = base * (.20 + .22 * sky + 1.05 * light) + .05 * pow(max(dot(n, normalize(lamp + v)), 0.), 24.);
  c *= .72 + .28 * smoothstep(0., .45, facing);
  colour = vec4(pow(c, vec3(1. / 2.2)), 1);
}`;

const PLAIN_V = `#version 300 es
layout(location = 0) in vec3 place; layout(location = 1) in vec3 normal; layout(location = 2) in vec4 tint;
uniform mat4 view; uniform vec3 lamp;
out vec4 T;
void main() {
  gl_Position = view * vec4(place, 1);
  float light = dot(normal, normal) > 0. ? .45 + .55 * max(dot(normal, lamp), 0.) : 1.;
  T = vec4(tint.rgb * light * tint.a, tint.a);
}`;
const PLAIN_F = `#version 300 es
precision highp float;
in vec4 T; out vec4 colour;
void main() { colour = T; }`;

const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = a => { const n = Math.hypot(...a) || 1; return a.map(v => v / n); };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255);
export const mix = (a, b, k) => a.map((v, i) => v + k * (b[i] - v));

/** A camera at `yaw` and `pitch` (radians) around `target`: matrix by columns, its axes and a projector to the canvas. */
function camera(target, yaw, pitch, distance, width, height) {
  const back = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)];
  const right = [Math.cos(yaw), 0, -Math.sin(yaw)], up = cross(back, right), eye = target.map((v, i) => v + distance * back[i]);
  const f = 1 / Math.tan(FOV / 2), near = .1, far = 60, A = (far + near) / (near - far), B = 2 * far * near / (near - far);
  const row = [right, up, back].map(a => [...a, -dot(a, eye)]), m = new Float32Array(16);
  for (let c = 0; c < 4; c++) m.set([row[0][c] * f * height / width, row[1][c] * f, row[2][c] * A + (c === 3 ? B : 0), -row[2][c]], 4 * c);
  const project = p => {
    const [x, y, z] = row.map(r => dot(r, p) + r[3]);
    return [(1 - f * height / width * x / z) / 2 * width, (1 + f * y / z) / 2 * height];
  };
  return { m, eye, right, up, back, project };
}

/** Bones and joints, `points` in canvas pixels. seen: which joints may be drawn. */
export function skeleton(pen, points, seen, thick) {
  pen.lineCap = "round";
  const side = (a, b) => a % 2 !== b % 2 ? MIDDLE : a % 2 ? LEFT : RIGHT;
  for (const under of [true, false])
    for (const [a, b] of LINKS) {
      if (!seen[a] || !seen[b]) continue;
      pen.strokeStyle = under ? UNDER : side(a, b);
      pen.lineWidth = under ? thick + 2 : thick;
      pen.beginPath(); pen.moveTo(...points[a]); pen.lineTo(...points[b]); pen.stroke();
    }
  for (let j = 5; j < 17; j++) {
    if (!seen[j]) continue;
    pen.fillStyle = MIDDLE; pen.strokeStyle = UNDER; pen.lineWidth = 1;
    pen.beginPath(); pen.arc(...points[j], thick, 0, 7); pen.fill(); pen.stroke();
  }
}

/** Give a canvas the pixels of its place on the page, and its pen the page's units. */
export function fit(canvas, pen) {
  const k = Math.min(devicePixelRatio || 1, 2), width = canvas.clientWidth, height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * k) || canvas.height !== Math.round(height * k)) {
    canvas.width = Math.round(width * k);
    canvas.height = Math.round(height * k);
  }
  pen?.setTransform(k, 0, 0, k, 0, 0);
  pen?.clearRect(0, 0, width, height);
  return { width, height };
}

export class Scene {
  constructor(canvas, ink, handle) {
    const gl = this.gl = canvas.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: true });
    if (!gl) throw new Error("This browser cannot show the 3D body: it has no WebGL 2.");
    Object.assign(this, { canvas, ink, pen: ink.getContext("2d"), mesh: null, target: null, reach: 1, since: 0, zoom: 1, ...HOME, goal: { ...HOME } });
    this.body = this.program(BODY_V, BODY_F);
    this.plain = this.program(PLAIN_V, PLAIN_F);
    this.vao = gl.createVertexArray();
    this.buffer = gl.createBuffer();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    [[3, 0], [3, 12], [4, 24]].forEach(([size, at], slot) => { gl.enableVertexAttribArray(slot); gl.vertexAttribPointer(slot, size, gl.FLOAT, false, 40, at); });
    gl.bindVertexArray(null);
    this.steer(handle);
  }

  program(vertex, fragment) {
    const gl = this.gl, p = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const s = gl.createShader(kind);
      gl.shaderSource(s, text);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(p));
    const at = {};
    for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
      const name = gl.getActiveUniform(p, i).name;
      at[name.replace("[0]", "")] = gl.getUniformLocation(p, name);
    }
    return { p, at };
  }

  /** The bytes of /mesh, see mesh_bytes() in gui/monitor.py. */
  setMesh(bytes) {
    const gl = this.gl, [n, faces, k] = new Uint32Array(bytes, 0, 3), vao = gl.createVertexArray();
    let at = 12;
    const take = (Type, count) => { const a = new Type(bytes, at, count); at += Math.ceil(a.byteLength / 4) * 4; return a; };
    const buffer = data => { gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); };
    const real = (slot, size, stride, offset) => { gl.enableVertexAttribArray(slot); gl.vertexAttribPointer(slot, size, gl.FLOAT, false, stride, offset); };
    gl.bindVertexArray(vao);
    buffer(take(Float32Array, 3 * n)); real(0, 3, 0, 0);
    buffer(take(Float32Array, 3 * n)); real(1, 3, 0, 0);
    buffer(take(Float32Array, k * n)); real(2, 4, 4 * k, 0); real(3, 1, 4 * k, 16);
    const index = take(Uint32Array, 3 * faces);
    buffer(take(Uint8Array, k * n));
    gl.enableVertexAttribArray(4); gl.vertexAttribIPointer(4, 4, gl.UNSIGNED_BYTE, k, 0);
    gl.enableVertexAttribArray(5); gl.vertexAttribIPointer(5, 1, gl.UNSIGNED_BYTE, k, 4);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, index, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    this.mesh = { vao, count: 3 * faces };
  }

  // ── where to look from ─────────────────────────────────────────────────

  look(name) {
    const quarter = Math.PI / 2;
    this.goal = { camera: { yaw: 0, pitch: 0 }, left: { yaw: -quarter, pitch: 0 }, right: { yaw: quarter, pitch: 0 }, above: { yaw: 0, pitch: 1.5 } }[name] ?? { ...HOME };
  }

  steer(element) {
    let from = null;
    element.addEventListener("pointerdown", e => { from = [e.clientX, e.clientY]; element.setPointerCapture(e.pointerId); });
    for (const end of ["pointerup", "pointercancel"]) element.addEventListener(end, () => { from = null; });
    element.addEventListener("pointermove", e => {
      if (!from) return;
      this.yaw = this.goal.yaw -= (e.clientX - from[0]) * .008;
      this.pitch = this.goal.pitch = Math.min(Math.max(this.goal.pitch + (e.clientY - from[1]) * .006, -1.5), 1.5);
      from = [e.clientX, e.clientY];
    });
    element.addEventListener("wheel", e => { e.preventDefault(); this.zoom = Math.min(Math.max(this.zoom * Math.exp(-e.deltaY * .0012), .4), 4); }, { passive: false });
    element.addEventListener("dblclick", () => { this.look(); this.zoom = 1; });
  }

  aim(p, dt, now, width, height, still) {
    const turn = still ? 1 : 1 - Math.exp(-dt / .12);
    this.yaw += turn * (this.goal.yaw - this.yaw);
    this.pitch += turn * (this.goal.pitch - this.pitch);
    if (p) {                                              // keep what the camera sees of the first person in the middle
      const seen = p.joints.filter((_, j) => j < 17 && p.seen[j]), all = seen.length >= 4 ? seen : p.joints;
      const lo = [0, 1, 2].map(i => Math.min(...all.map(j => j[i]))), hi = [0, 1, 2].map(i => Math.max(...all.map(j => j[i])));
      const centre = lo.map((v, i) => (v + hi[i]) / 2), reach = Math.max(.65, .5 * Math.hypot(...hi.map((v, i) => v - lo[i])) + .2);
      const k = this.target && now - this.since < 3000 ? 1 - Math.exp(-dt / .7) : 1;
      this.target = this.target ? mix(this.target, centre, k) : centre;
      this.reach += k * (reach - this.reach);
      this.since = now;
    }
    const distance = this.reach / Math.sin(FOV / 2) / Math.min(1, width / height) / this.zoom;
    return camera(this.target ?? [0, 0, 0], this.yaw, this.pitch, distance, width, height);
  }

  // ── drawing ────────────────────────────────────────────────────────────

  /** layer: "both", "model" or "skeleton". boxes: as the monitor sends them, `place` in metres. */
  draw(people, boxes, layer, dt, now, still) {
    const gl = this.gl, { width, height } = fit(this.ink, this.pen);
    fit(this.canvas);
    if (!width || !height) return;
    const cam = this.aim(people[0], dt, now, width, height, still), lamp = unit(cam.back.map((v, i) => v + .55 * cam.up[i] - .45 * cam.right[i]));
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const placed = boxes.filter(b => b.place);
    this.shapes(cam, lamp, gl.LINES, this.grid());
    this.shapes(cam, lamp, gl.TRIANGLES, placed.filter(b => b.label !== "main_box").flatMap(b => cube(b, 1)));
    if (layer !== "skeleton" && this.mesh) {
      const { p, at } = this.body;
      gl.useProgram(p);
      gl.uniformMatrix4fv(at.view, false, cam.m); gl.uniform3fv(at.eye, cam.eye); gl.uniform3fv(at.lamp, lamp);
      gl.bindVertexArray(this.mesh.vao);
      for (const guessed of [false, true]) {
        gl.uniform1i(at.guessed, guessed ? 1 : 0);
        gl.depthMask(!guessed);
        for (const q of people) {
          gl.uniform4fv(at.bones, q.bones); gl.uniform3fv(at.turns, q.turns); gl.uniform1fv(at.firm, q.firm);
          gl.drawElements(gl.TRIANGLES, this.mesh.count, gl.UNSIGNED_INT, 0);
        }
      }
      gl.depthMask(true);
    }
    this.shapes(cam, lamp, gl.LINES, placed.flatMap(edges));

    if (layer !== "model")
      for (const p of people) {
        const flat = p.joints.map(cam.project);
        this.pen.globalAlpha = .3;
        skeleton(this.pen, flat, Array(17).fill(true), 2);                      // all of it faintly, guessed joints too
        this.pen.globalAlpha = 1;
        skeleton(this.pen, flat, p.seen, 3);
      }
    this.axes(cam, height);
  }

  /** rows: [x, y, z, normal x, y, z, red, green, blue, alpha], one per corner. */
  shapes(cam, lamp, kind, rows) {
    if (!rows.length) return;
    const gl = this.gl, { p, at } = this.plain;
    gl.useProgram(p);
    gl.uniformMatrix4fv(at.view, false, cam.m); gl.uniform3fv(at.lamp, lamp);
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(rows.flat()), gl.STREAM_DRAW);
    gl.drawArrays(kind, 0, rows.length);
    gl.bindVertexArray(null);
  }

  /** Half-metre squares a metre behind the first person, fixed to the payload camera. */
  grid() {
    const [x, y] = (this.target ?? [0, 0]).map(v => Math.round(v * 2) / 2), z = -1, rows = [];
    const line = (a, b, strong) => rows.push(...[a, b].map(q => [...q, z, 0, 0, 0, .60, .68, .76, strong ? .30 : .13]));
    for (let i = -4; i <= 4; i++) {
      line([x + i / 2, y - 2], [x + i / 2, y + 2], x + i / 2 === 0);
      line([x - 2, y + i / 2], [x + 2, y + i / 2], y + i / 2 === 0);
    }
    return rows;
  }

  axes(cam, height) {
    const pen = this.pen, at = [58, height - 46];
    pen.font = `11px ${getComputedStyle(this.ink).fontFamily}`;
    pen.lineWidth = 1.5;
    pen.textAlign = "center";
    pen.textBaseline = "middle";
    pen.strokeStyle = pen.fillStyle = "#98a4b0";
    for (const [name, axis] of [["right", [1, 0, 0]], ["up", [0, 1, 0]], ["camera", [0, 0, 1]]]) {
      const x = dot(cam.right, axis), y = -dot(cam.up, axis);
      if (Math.hypot(x, y) < .55) continue;               // it points at the viewer
      pen.beginPath(); pen.moveTo(...at); pen.lineTo(at[0] + 22 * x, at[1] + 22 * y); pen.stroke();
      pen.fillText(name, at[0] + 34 * x, at[1] + 32 * y);
    }
  }
}

const SIDES = [[0, 1, 3, 2, [-1, 0, 0]], [4, 6, 7, 5, [1, 0, 0]], [0, 4, 5, 1, [0, -1, 0]], [2, 3, 7, 6, [0, 1, 0]], [0, 2, 6, 4, [0, 0, -1]], [1, 5, 7, 3, [0, 0, 1]]];
const corners = ([x, y, z, w, h, d]) => [0, 1, 2, 3, 4, 5, 6, 7].map(i => [x + (i & 4 ? w : -w) / 2, y + (i & 2 ? h : -h) / 2, z + (i & 1 ? d : -d) / 2]);

function cube(box, alpha) {
  const c = corners(box.place), tint = rgb(COLOURS[box.label] ?? "#9fb4c9");
  return SIDES.flatMap(([a, b, d, e, n]) => [a, b, d, a, d, e].map(i => [...c[i], ...n, ...tint, alpha]));
}

function edges(box) {
  const c = corners(box.place), tint = rgb(COLOURS[box.label] ?? "#9fb4c9");
  return [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]].flat().map(i => [...c[i], 0, 0, 0, ...tint, .9]);
}
