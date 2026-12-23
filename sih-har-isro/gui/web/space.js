// Everything the graphics card draws: space, Earth's horizon, the camera picture and the bodies. WebGL 2, no library.

const BONES = 24;

const NOISE = `
float hash(vec3 p) { p = fract(p * vec3(.1031, .1030, .0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float noise(vec3 p) {
  vec3 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
}
float fbm(vec3 p) { float s = 0., a = .5; for (int i = 0; i < 5; i++) { s += a * noise(p); p = p * 2.03 + 7.1; a *= .5; } return s; }
`;

const FULL = `#version 300 es
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1., 0, 1); }`;

// The sun stands on the horizon at the step being done. West of it the finished steps lie in daylight.
const SKY = `#version 300 es
precision highp float;
uniform vec2 size; uniform float dpr, sun, time, all; uniform vec3 limb;
out vec4 colour;
${NOISE}
vec3 stars(vec2 p, float cell, float rare) {
  vec2 id = floor(p / cell);
  vec3 h = vec3(hash(vec3(id, 1.)), hash(vec3(id, 2.)), hash(vec3(id, 3.)));
  if (h.z > rare) return vec3(0);
  vec2 at = (id + .15 + .7 * h.xy) * cell;
  float b = pow(hash(vec3(id, 4.)), 5.), d = length(p - at);
  vec3 tint = mix(vec3(1., .82, .66), vec3(.72, .84, 1.), hash(vec3(id, 5.)));
  return tint * (.16 + 1.1 * b) * exp(-d * d / (.32 + .7 * b));
}
void main() {
  vec2 p = vec2(gl_FragCoord.x, size.y * dpr - gl_FragCoord.y) / dpr, d = p - limb.xy;
  float h = length(d) - limb.z, x = p.x - sun, wide = size.x / 1440.;
  float day = max(all, smoothstep(50. * wide, -90. * wide, x));
  float glow = (1. - all) * exp(-abs(x) / (170. * wide));
  vec3 air = mix(vec3(.012, .035, .085), vec3(.13, .42, 1.), day) + vec3(1., .36, .08) * glow * .9, c = vec3(0);
  if (h > -1.5) {
    float up = max(h, 0.);
    c += (stars(p, 46., .30) + stars(p + 300., 95., .5) + stars(p + 900., 21., .10) * .55) * smoothstep(4., 90., up) * (1. - .75 * exp(-up / 140.) * max(day, glow));
    c += air * exp(-up / 10.) + mix(vec3(0), vec3(.75, .92, 1.), day) * exp(-up / 2.6) * .8;
    c += vec3(.05, .20, .55) * day * exp(-up / 42.) * .35;
    c += vec3(.16, .62, .30) * (1. - day) * (1. - glow) * .14 * exp(-pow((up - 17.) / 3.4, 2.));
  }
  if (h < 1.5) {
    vec3 n = vec3(d.x, -d.y, 0) / limb.z;
    n.z = sqrt(max(0., 1. - dot(n.xy, n.xy)));
    float a = time * .0011, s = sin(a), k = cos(a);
    vec3 q = vec3(n.x, k * n.y - s * n.z, s * n.y + k * n.z);
    float warp = fbm(q * 26.), cloud = smoothstep(.50, .78, fbm(q * vec3(46., 60., 60.) + 2.4 * warp)), land = smoothstep(.53, .57, fbm(q * 11. + 3.));
    vec3 ground = mix(vec3(.008, .050, .13), mix(vec3(.05, .075, .035), vec3(.15, .11, .06), fbm(q * 40.)), land);
    vec3 lit = mix(ground, vec3(.42, .47, .55), cloud * .85) * (day * .62 + glow * vec3(.62, .26, .10));
    float town = pow(noise(q * 330.), 9.) * smoothstep(.42, .7, fbm(q * 60. + 9.)) * land * (1. - cloud);
    vec3 e = lit + vec3(1., .62, .28) * town * 5. * (1. - day) * (1. - glow);
    e += air * exp(min(h, 0.) / 9.) * .85 + air * exp(min(h, 0.) / 60.) * .12;
    c = mix(e, c, smoothstep(-1.2, 1.2, h));
  }
  float r = length(vec2(x, h * (h > 0. ? 1.6 : 3.5)));
  c += (1. - all) * (vec3(1., .50, .18) * exp(-r / 60.) * .55 + vec3(1., .86, .66) * exp(-r / 13.) * 1.3);
  c += (hash(vec3(gl_FragCoord.xy, 1.)) - .5) / 200.;
  colour = vec4(pow(1. - exp(-1.5 * max(c, 0.)), vec3(1. / 1.9)), 1);
}`;

const COPY = `#version 300 es
precision highp float;
uniform sampler2D image; uniform vec2 at, room; uniform float corner; uniform bool flip;
out vec4 colour;
void main() {
  vec2 p = gl_FragCoord.xy - at, uv = p / room;
  vec2 q = abs(p - room / 2.) - room / 2. + corner;
  float edge = length(max(q, 0.)) + min(max(q.x, q.y), 0.) - corner;
  colour = vec4(texture(image, flip ? vec2(uv.x, 1. - uv.y) : uv).rgb, clamp(.5 - edge, 0., 1.));
}`;

const BODY_V = `#version 300 es
layout(location = 0) in vec3 place; layout(location = 1) in vec3 normal; layout(location = 2) in vec4 weight; layout(location = 3) in float weight5;
layout(location = 4) in uvec4 bone; layout(location = 5) in uint bone5; layout(location = 6) in vec3 colour;
uniform vec4 bones[${3 * BONES}]; uniform vec3 turns[${3 * BONES}]; uniform float firm[${BONES}];
uniform mat4 view; uniform vec3 flat_;        // flat_: unit and half the picture's size, for drawing over it
out vec3 N, R, P, C; out float sure, hold; out vec4 part;
void main() {
  vec3 a = vec3(0), n = vec3(0); sure = 0.; hold = 0.; part = vec4(0);
  for (int i = 0; i < 5; i++) {
    int b = int(i < 4 ? bone[i] : bone5); float w = i < 4 ? weight[i] : weight5;
    a += w * vec3(dot(bones[3 * b], vec4(place, 1)), dot(bones[3 * b + 1], vec4(place, 1)), dot(bones[3 * b + 2], vec4(place, 1)));
    n += w * vec3(dot(turns[3 * b], normal), dot(turns[3 * b + 1], normal), dot(turns[3 * b + 2], normal));
    sure += w * firm[b];
    // helper bones 16 to 23: shoulders, elbows, hips, knees
    if (b == 5 || b == 6 || b == 8 || b == 9 || b == 18 || b == 19) hold += w;
    if (b == 3) part.x += w; else if (b == 5 || b == 6 || b == 8 || b == 9) part.y += w;
    else if (b == 18 || b == 19) { part.y += w * .5; part.z += w * .5; }
    else if (b == 12 || b == 15) part.w += w;
    else if (b == 0 || b == 10 || b == 11 || b == 13 || b == 14 || b >= 20) part.z -= w; else part.z += w;
  }
  N = n; R = place; P = a; C = colour;
  gl_Position = flat_.x > 0. ? vec4(a.x * flat_.x / flat_.y, a.y * flat_.x / flat_.z, -a.z * .12, 1) : view * vec4(a, 1);
}`;

// mode 0: solid. 1: over the camera picture. 2: glass, for guessed parts and for the skeleton view.
const BODY_F = `#version 300 es
precision highp float;
in vec3 N, R, P, C; in float sure, hold; in vec4 part;
uniform int mode; uniform bool suit; uniform vec3 eye, sunward, skin, shirt, trousers; uniform vec4 boxes[4]; uniform vec4 where_; uniform float solid;
out vec4 colour;
${NOISE}
vec3 around(vec3 d) {                         // what a visor mirrors: black sky, blue Earth, the sun
  vec3 c = mix(vec3(.02, .10, .30), vec3(.30, .55, .95), smoothstep(-.9, -.25, d.y)) * smoothstep(-.16, -.24, d.y);
  c += vec3(.35, .65, 1.) * exp(-abs(d.y + .18) * 26.) * .9;
  return c + vec3(1., .85, .6) * pow(max(dot(d, normalize(vec3(-.45, .62, .64))), 0.), 220.) * 7.;
}
void main() {
  vec3 n = normalize(N), v = mode == 1 ? vec3(0, 0, 1) : normalize(eye - P);
  float rim = pow(1. - max(dot(n, v), 0.), 3.);
  if (mode == 2) {
    float line = smoothstep(.55, .95, abs(fract(R.y * 34.) * 2. - 1.));
    float a = (.05 + .75 * pow(1. - abs(dot(n, v)), 2.2) + .07 * line) * (solid > 0. ? 1. : smoothstep(.62, .38, sure));
    if (a < .004) discard;
    colour = vec4(vec3(.36, .68, 1.) * a, 0);
    return;
  }
  if (sure < .5) discard;
  if (mode == 1) {
    vec2 at = gl_FragCoord.xy - where_.xy; at.y = where_.w - at.y;
    if (hold < .5) for (int i = 0; i < 4; i++) if (all(greaterThan(at, boxes[i].xy)) && all(lessThan(at, boxes[i].zw))) discard;
  }
  vec3 base; float gloss = .10, tight = 18.;
  float weave = noise(R * 420.) - .5, fold = fbm(R * vec3(26., 60., 26.)) - .5;
  bool visor = suit && C.r > C.b * 1.7;
  if (suit) {
    base = C;
    if (base.r > .6 && !visor) {              // white fabric: seams around the limbs, a red band on arms and legs
      base = vec3(.80, .81, .83);
      float seam = min(abs(fract(R.y * 7.5 + .2) - .5), .5) * 2.;
      base *= 1. - .20 * smoothstep(.10, .0, seam) * (1. - part.x);
      if (part.x < .1 && (abs(R.y - .235) < .016 || abs(length(R.xy - vec2(sign(R.x) * .18, -.47)) - .125) < .014)) base = vec3(.62, .07, .05);
    } else if (!visor) { base = base.b > base.r * 1.25 ? vec3(.16, .30, .52) : vec3(.30, .32, .36); gloss = .22; }
  } else {
    bool cap = part.x > .5 && (R.y < -.715 + .35 * max(-R.z - .02, 0.) || (R.z > .012 && R.y < -.635)) && R.y < -.61;
    base = part.x > .5 && R.y < -.575 || part.y > .5 ? skin : part.w > .5 ? vec3(.10, .11, .13) : part.z > 0. ? shirt : trousers;
    if (cap) base = vec3(.045, .032, .026);
    if (base == skin) { weave = 0.; fold *= .15; gloss = .16; }
  }
  base = pow(base, vec3(2.2));
  if (!visor) {
    vec3 g = vec3(dFdx(fold), dFdy(fold), 0);
    n = normalize(n - (mode == 1 ? .25 : .55) * g * 3. + weave * .05);
  }
  vec3 key = normalize(vec3(-.45, .62, .64));
  float light = max((dot(n, key) + .18) / 1.18, 0.), shine = pow(max(dot(n, normalize(key + v)), 0.), tight) * gloss;
  vec3 c = base * (vec3(1.55, 1.46, 1.34) * light + vec3(.030, .036, .050) + vec3(.10, .26, .62) * max(.12 - n.y * .75, 0.));
  c += shine * light + vec3(.12, .30, .70) * rim * max(.25 - n.y, 0.) * .55;
  c += vec3(1., .56, .24) * rim * max(dot(n, sunward), 0.) * 2.6;
  if (visor) {
    vec3 r = reflect(-v, n);
    vec3 world = around(r);                    // a gold mirror
    c = vec3(1., .60, .16) * (.10 + .20 * light + 1.5 * dot(world, vec3(.3, .5, .2))) + world * (.12 + .5 * rim);
  }
  if (mode == 0 && gl_FrontFacing) c = vec3(.004, .014, .040);         // the inside, where the seen part ends
  if (mode == 0) c += vec3(.10, .42, 1.) * smoothstep(.62, .5, sure);
  c = pow(1. - exp(-1.35 * c), vec3(1. / 2.2));
  colour = vec4(c, mode == 1 ? (suit ? .80 : mix(.78, .30, smoothstep(.3, .7, part.x))) : 1.);
  colour.rgb *= colour.a;
}`;

const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = a => { const n = Math.hypot(...a) || 1; return a.map(v => v / n); };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** A camera at `yaw` and `pitch` (radians) around `target`, which appears in the middle of `room`, a part of the
    `width` x `height` page. Returns the matrix (by columns), its place and a projector to the page. */
export function camera({ target, yaw, pitch, distance, room, width, height, fov }) {
  const back = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)];
  const eye = target.map((v, i) => v + distance * back[i]);
  const right = unit(cross([0, 1, 0], back)), up = cross(back, right);
  const f = room.height / height / Math.tan(fov / 2), near = .1, far = 60, A = (far + near) / (near - far), B = 2 * far * near / (near - far);
  const row = [[...right, -dot(right, eye)], [...up, -dot(up, eye)], [...back, -dot(back, eye)]];
  const m = new Float32Array(16), x = (2 * room.x + room.width) / width - 1, y = 1 - (2 * room.y + room.height) / height;
  for (let c = 0; c < 4; c++) {
    m[4 * c] = row[0][c] * f * height / width - x * row[2][c];
    m[4 * c + 1] = row[1][c] * f - y * row[2][c];
    m[4 * c + 2] = row[2][c] * A + (c === 3 ? B : 0);
    m[4 * c + 3] = -row[2][c];
  }
  const project = p => {
    const v = [0, 1, 3].map(r => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);
    return [(v[0] / v[2] + 1) / 2 * width, (1 - v[1] / v[2]) / 2 * height];
  };
  return { m, eye, target, right, project };
}

export class Space {
  constructor(canvas) {
    const gl = this.gl = canvas.getContext("webgl2", { antialias: true, alpha: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("This browser cannot draw the monitor: it has no WebGL 2.");
    this.canvas = canvas;
    this.meshes = {};
    this.sky = this.program(FULL, SKY);
    this.copy = this.program(FULL, COPY);
    this.body = this.program(BODY_V, BODY_F);
    this.none = gl.createVertexArray();
    this.picture = this.texture();
    this.backdrop = this.texture();
    this.buffer = gl.createFramebuffer();
    this.skyAt = -1e9;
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

  texture() {
    const gl = this.gl, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
      gl.texParameteri(gl.TEXTURE_2D, k, v);
    return t;
  }

  /** The bytes of /mesh/<outfit>, see mesh_bytes() in gui/monitor.py. */
  addMesh(outfit, bytes) {
    const gl = this.gl, [n, faces, k] = new Uint32Array(bytes, 0, 3), vao = gl.createVertexArray();
    let at = 12;
    const take = (Type, count) => { const a = new Type(bytes, at, count); at += Math.ceil(a.byteLength / 4) * 4; return a; };
    const buffer = data => { gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); };
    const real = (slot, size, type, stride, offset, norm) => { gl.enableVertexAttribArray(slot); gl.vertexAttribPointer(slot, size, type, norm, stride, offset); };
    gl.bindVertexArray(vao);
    buffer(take(Float32Array, 3 * n)); real(0, 3, gl.FLOAT, 0, 0);
    buffer(take(Float32Array, 3 * n)); real(1, 3, gl.FLOAT, 0, 0);
    buffer(take(Float32Array, k * n)); real(2, 4, gl.FLOAT, 4 * k, 0); real(3, 1, gl.FLOAT, 4 * k, 16);
    const index = take(Uint32Array, 3 * faces);
    buffer(take(Uint8Array, k * n));
    gl.enableVertexAttribArray(4); gl.vertexAttribIPointer(4, 4, gl.UNSIGNED_BYTE, k, 0);
    gl.enableVertexAttribArray(5); gl.vertexAttribIPointer(5, 1, gl.UNSIGNED_BYTE, k, 4);
    const bgr = take(Uint8Array, 3 * n), rgb = new Uint8Array(4 * n);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) rgb[4 * i + c] = bgr[3 * i + 2 - c];
    buffer(rgb); real(6, 3, gl.UNSIGNED_BYTE, 4, 0, true);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, index, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    this.meshes[outfit] = { vao, count: 3 * faces };
  }

  /** Start a picture: size the canvas and lay down the sky. sun: its x on the horizon; all: 1 when every step is done. */
  begin(width, height, dpr, limb, sun, all, now, still) {
    const gl = this.gl, W = Math.round(width * dpr), H = Math.round(height * dpr);
    const sized = this.canvas.width !== W || this.canvas.height !== H;
    if (sized) { this.canvas.width = W; this.canvas.height = H; }
    Object.assign(this, { width, height, dpr });
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.none);
    // The Earth turns slowly: painting it twelve times a second is enough, and leaves the graphics card to the networks.
    if (sized || now - this.skyAt > (still ? 1000 : 83) || Math.abs(sun - this.sunWas) > .5 || all !== this.allWas) {
      Object.assign(this, { skyAt: now, sunWas: sun, allWas: all });
      gl.bindTexture(gl.TEXTURE_2D, this.backdrop);
      if (sized) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.buffer);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.backdrop, 0);
      gl.viewport(0, 0, W, H);
      const { p, at } = this.sky;
      gl.useProgram(p);
      gl.uniform2f(at.size, width, height); gl.uniform1f(at.dpr, dpr); gl.uniform1f(at.sun, sun); gl.uniform1f(at.all, all);
      gl.uniform1f(at.time, still ? 0 : now / 1000); gl.uniform3f(at.limb, limb.x, limb.y, limb.r);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }
    gl.clearDepth(1);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    this.image(this.backdrop, { x: 0, y: 0, width, height }, 0, false);
  }

  /** A place on the page (CSS pixels) as a viewport. */
  port(r) {
    const k = this.dpr, v = [Math.round(r.x * k), Math.round((this.height - r.y - r.height) * k), Math.round(r.width * k), Math.round(r.height * k)];
    this.gl.viewport(...v);
    return v;
  }

  image(texture, rect, corner, flip) {
    const gl = this.gl, v = this.port(rect), { p, at } = this.copy;
    gl.useProgram(p);
    gl.bindVertexArray(this.none);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.uniform2f(at.at, v[0], v[1]); gl.uniform2f(at.room, v[2], v[3]); gl.uniform1f(at.corner, corner * this.dpr); gl.uniform1i(at.flip, flip);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  video(bitmap, rect, corner) {
    const gl = this.gl;
    if (bitmap !== this.shown) {
      gl.bindTexture(gl.TEXTURE_2D, this.picture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, bitmap);
      this.shown = bitmap;
    }
    this.image(this.picture, rect, corner, true);
  }

  person(p, mode, whole) {
    const gl = this.gl, mesh = this.meshes[p.outfit], { at } = this.body, look = p.look ?? {};
    if (!mesh) return;
    gl.uniform4fv(at.bones, p.bones); gl.uniform3fv(at.turns, p.turns); gl.uniform1fv(at.firm, p.firm);
    gl.uniform1i(at.mode, mode); gl.uniform1i(at.suit, p.outfit === "suit"); gl.uniform1f(at.solid, whole ? 1 : 0);
    gl.uniform3fv(at.skin, look.skin ?? [.80, .62, .50]); gl.uniform3fv(at.shirt, look.shirt ?? [.20, .32, .52]); gl.uniform3fv(at.trousers, look.trousers ?? [.52, .47, .38]);
    gl.bindVertexArray(mesh.vao);
    gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_INT, 0);
  }

  /** The bodies over the camera picture. Only arms and hands are drawn over `boxes` (picture pixels). */
  over(people, rect, size, boxes) {
    const gl = this.gl, v = this.port(rect), { p, at } = this.body, k = v[2] / size[0], where = new Float32Array(16);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(...v);
    gl.useProgram(p);
    boxes.slice(0, 4).forEach((b, i) => where.set(b.map(q => q * k), 4 * i));
    gl.uniform4fv(at.boxes, where); gl.uniform4f(at.where_, ...v);
    gl.uniform3f(at.sunward, 0, 0, -1);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.enable(gl.DEPTH_TEST);
    for (const q of [...people].reverse()) {             // the largest, nearest one last
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.uniform3f(at.flat_, q.unit, size[0] / 2, size[1] / 2);
      gl.colorMask(false, false, false, false);          // first its shape, so that no far side shines through
      this.person(q, 1);
      gl.colorMask(true, true, true, true);
      gl.depthFunc(gl.EQUAL);
      this.person(q, 1);
      gl.depthFunc(gl.LESS);
    }
    gl.disable(gl.SCISSOR_TEST);
  }

  /** The bodies in space, seen by `cam`. glass: see-through, for the skeleton inside. sun: -1 left to 1 right. */
  scene(people, cam, glass, sun) {
    const gl = this.gl, { p, at } = this.body, away = unit(cam.right.map((v, i) => v * sun * 1.4 + (i === 1 ? -.25 : 0) - (cam.eye[i] - cam.target[i]) * .35));
    this.port({ x: 0, y: 0, width: this.width, height: this.height });
    gl.enable(gl.DEPTH_TEST); gl.clear(gl.DEPTH_BUFFER_BIT); gl.disable(gl.BLEND);
    gl.useProgram(p);
    gl.uniformMatrix4fv(at.view, false, cam.m); gl.uniform3fv(at.eye, cam.eye); gl.uniform3f(at.flat_, 0, 1, 1);
    gl.uniform3fv(at.sunward, away);
    if (!glass) for (const q of people) this.person(q, 0);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); gl.depthMask(false);
    for (const q of people) this.person(q, 2, glass);
    gl.depthMask(true);
    gl.disable(gl.DEPTH_TEST);
  }
}
