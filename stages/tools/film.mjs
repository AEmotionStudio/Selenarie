// Films a splat that moves, with the converter's own renderer, so that it looks exactly as a still one does.
//
//   node film.mjs plan.json
//
// The plan, written by stages/render/run.py:
//   splat, rig        the finished splat and motion/tracked.motion; or instead of both
//   pack, most        a splat for every moment: { file, parts: [[start, bytes, packed?], ...] } says where they lie in
//                     the zip, and most is how many splats the largest has. Only one is in memory at a time.
//                     The movement may also be a list of which splats are there in which frame: a scene that moves.
//   track             a camera for every picture: position, target, fov
//   cuts              the pictures after which the camera jumps, so that nothing is blurred across
//   moments           for every picture the frame of the movement when the shutter opens, in its middle, when it closes
//   shutter           0 for sharp pictures, or the part of a picture's time that is blurred together
//   width, height, near, background {r g b a}, gpu (its name), out (pictures are called <out>.0000.png and so on)
//
// The converter's command line films one unmoving splat. Its library takes any splats the graphics card can
// read, so here every splat is moved on the card, right before it is drawn.
import { openSync, readFileSync, readSync } from "node:fs";
import { writeFile } from "node:fs/promises";
import { promisify } from "node:util";
import { constants, crc32, deflate, inflateRawSync } from "node:zlib";
import { MemoryReadFileSystem, GaussianRenderer, createChunkDataPool, readFile } from "@playcanvas/splat-transform";
import { BUFFERUSAGE_COPY_DST, BindStorageBufferFormat, SHADERSTAGE_COMPUTE, StorageBuffer, Vec3, WebgpuGraphicsDevice } from "playcanvas";
import { create, globals } from "webgpu";

process.on("uncaughtException", (error) => fail(error.message));
const plan = JSON.parse(readFileSync(process.argv[2], "utf8"));
const { width, height } = plan;

async function graphicsCard() {
  const canvas = { width, height, getContext: () => null, getBoundingClientRect: () => ({ left: 0, top: 0, width, height, right: width, bottom: height }) };
  Object.assign(globalThis, globals, { window: { navigator: { userAgent: "node" } }, document: { createElement: () => canvas } });
  window.navigator.gpu = create(plan.gpu ? [`adapter=${plan.gpu}`] : []);
  const device = new WebgpuGraphicsDevice(canvas, { antialias: false, depth: false, stencil: false });
  await device.createDevice();
  // Without this a card that runs out of memory gives black frames and no error.
  device.wgpu.addEventListener("uncapturederror", (e) => fail(`the graphics card gave up: ${e.error.message}`));
  device.wgpu.lost.then((why) => why.reason !== "destroyed" && fail(`the graphics card gave up: ${why.message}`));
  return device;
}
function fail(why) {
  console.error(`Error: ${why}`);
  process.exit(1);
}

/** One splat of the zip. */
const zip = plan.pack && openSync(plan.pack.file);
function unpacked(which) {
  const [start, bytes, packed] = plan.pack.parts[which];
  const head = Buffer.alloc(30);
  readSync(zip, head, 0, 30, start);
  const data = Buffer.alloc(bytes);
  readSync(zip, data, 0, bytes, start + 30 + head.readUInt16LE(26) + head.readUInt16LE(28));
  return packed ? inflateRawSync(data) : data;
}

/** The splats of a file as the renderer wants them: place; turn, size and opacity; colour. Both kinds have y pointing down. */
async function read(data, inputFormat) {
  const files = new MemoryReadFileSystem();
  files.set("splat", data);
  const pool = createChunkDataPool();
  const [source] = await readFile({ filename: "splat", inputFormat, options: {}, params: [], fileSystem: files });
  const { lodCounts: [count], layouts, chunkSize, shBands, model } = source.meta;
  const out = { count, shBands, model };
  for (const layer of ["position", "geometric", "color"]) out[layer] = new Float32Array((count * layouts[layer].stride) / 4);
  for (let chunkIndex = 0, start = 0; start < count; chunkIndex++, start += chunkSize) {
    const rows = Math.min(chunkSize, count - start);
    const taken = {};
    for (const layer of ["position", "geometric", "color"]) taken[layer] = pool.acquire(layer, layouts[layer], rows);
    await source.read({ chunkIndex, lod: 0, ...taken });
    for (const [layer, data] of Object.entries(taken)) {
      const width = layouts[layer].stride / 4;
      out[layer].set(new Float32Array(data.data, 0, rows * width), start * width);
      data.release();
    }
  }
  source.close?.();
  return out;
}

const shader = (sh, antialiased, tied) => (first) => /* wgsl */ `
@group(0) @binding(${first}) var<storage, read> place: array<f32>;
@group(0) @binding(${first + 1}) var<storage, read> shape: array<f32>;
@group(0) @binding(${first + 2}) var<storage, read> colour: array<f32>;
@group(0) @binding(${first + 3}) var<storage, read> tie: array<vec2<u32>>;      // four times weight + 256 * node, 16 bits each
@group(0) @binding(${first + 4}) var<storage, read> nodes: array<vec4<f32>>;    // turn (w x y z), dual; [last]: how many splats

fn times(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(a.x * b.x - dot(a.yzw, b.yzw), a.x * b.yzw + b.x * a.yzw + cross(a.yzw, b.yzw));
}
fn turned(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> { return v + 2.0 * cross(q.yzw, cross(q.yzw, v) + q.x * v); }

struct Move { turn: vec4<f32>, shift: vec3<f32> }
fn moved(j: u32) -> Move {
  ${tied ? `
  let both = vec4<u32>(tie[j].x & 0xffffu, tie[j].x >> 16u, tie[j].y & 0xffffu, tie[j].y >> 16u);
  let who = both >> vec4<u32>(8u);
  let share = vec4<f32>(both & vec4<u32>(255u)) / 255.0;
  var q = vec4<f32>(0.0);
  var d = vec4<f32>(0.0);
  for (var i = 0u; i < 4u; i++) {
    let one = nodes[2u * who[i]];
    let w = select(share[i], -share[i], dot(q, one) < 0.0);
    q += w * one;
    d += w * nodes[2u * who[i] + 1u];
  }
  let size = length(q);
  q /= size;
  d /= size;
  return Move(q, 2.0 * times(d, vec4<f32>(q.x, -q.yzw)).yzw);` : "return Move(vec4<f32>(1.0, 0.0, 0.0, 0.0), vec3<f32>(0.0));"}
}

fn inputGaussian(j: u32) -> InputGaussian {
  let m = moved(j);
  let s = 8u * j;
  var g: InputGaussian;
  g.valid = j < u32(nodes[arrayLength(&nodes) - 1u].x);
  g.center = turned(m.turn, vec3<f32>(place[3u * j], place[3u * j + 1u], place[3u * j + 2u])) + m.shift;
  g.rotation = times(m.turn, vec4<f32>(shape[s], shape[s + 1u], shape[s + 2u], shape[s + 3u]));
  g.scale = exp(vec3<f32>(shape[s + 4u], shape[s + 5u], shape[s + 6u]));
  g.transform = INPUT_IDENTITY;
  g.opacity = shape[s + 7u];
  g.antialiased = ${antialiased};
  return g;
}

fn inputColor(j: u32, towards: vec3<f32>) -> vec3<f32> {
  let s = ${3 + 3 * sh}u * j;
  var c = 0.28209479177387814 * vec3<f32>(colour[s], colour[s + 1u], colour[s + 2u]);
  ${sh ? `
  // Shine that depends on the view turns along with the splat.
  let q = moved(j).turn;
  let v = turned(vec4<f32>(q.x, -q.yzw), towards);
  let x = v.x; let y = v.y; let z = v.z;
  let b = array<f32, 15>(
    -0.4886025119029199 * y, 0.4886025119029199 * z, -0.4886025119029199 * x,
    1.0925484305920792 * x * y, -1.0925484305920792 * y * z, 0.31539156525252005 * (2.0 * z * z - x * x - y * y),
    -1.0925484305920792 * x * z, 0.5462742152960396 * (x * x - y * y),
    -0.5900435899266435 * y * (3.0 * x * x - y * y), 2.890611442640554 * x * y * z, -0.4570457994644658 * y * (4.0 * z * z - x * x - y * y),
    0.3731763325901154 * z * (2.0 * z * z - 3.0 * x * x - 3.0 * y * y), -0.4570457994644658 * x * (4.0 * z * z - x * x - y * y),
    1.445305721320277 * z * (x * x - y * y), -0.5900435899266435 * x * (x * x - 3.0 * y * y));
  for (var k = 0u; k < ${sh}u; k++) {
    c += b[k] * vec3<f32>(colour[s + 3u + k], colour[s + ${3 + sh}u + k], colour[s + ${3 + 2 * sh}u + k]);
  }` : ""}
  return c + 0.5;
}
`;

const device = await graphicsCard();
const buffer = (bytes) => new StorageBuffer(device, Math.max(16, bytes), BUFFERUSAGE_COPY_DST);
const put = (to, data, at = 0) => to.write(at, data, 0, data.length);

const still = plan.pack ? await read(unpacked(0), "spz") : await read(readFileSync(plan.splat), "ply");
// 3, 8 or 15 numbers per colour; the few files with a fourth band lose it here, as they do in the viewer.
const sh = [0, 3, 8, 15, 15][still.shBands];
const colourWidth = 3 + 3 * sh;
// motion/tracked.motion: see stages/motion/tracked.py
const rig = plan.rig && new Uint8Array(readFileSync(plan.rig)).buffer;
const start = rig && 12 + new DataView(rig).getUint32(8, true);
const about = rig ? JSON.parse(new TextDecoder().decode(new Uint8Array(rig, 12, start - 12))) : { frames: plan.pack.parts.length, nodes: 0 };
if (rig && about.splats !== still.count) throw new Error("the movement belongs to another version of this splat");
const [T, K] = [about.frames, about.nodes];
const kept = rig && new Float32Array(rig, start, T * K * 8);
const numbers = rig && kept.map((_, i) => kept[4 * (i >> 2) + ((i + 3) & 3)]); // w first
const most = plan.most ?? (about.moments ? atOnce() : still.count);
const buffers = [buffer(most * 12), buffer(most * 32), buffer(most * colourWidth * 4), buffer(rig ? most * 8 : 16), buffer((2 * K + 1) * 16)];

function atOnce() {
  const each = new Uint32Array(T + 1);
  new Uint16Array(rig, start, still.count * 4).forEach((frame, i) => i % 4 || each[frame]++);
  return each[0] + each.subarray(1).reduce((a, b) => Math.max(a, b), 0);
}

function load(splats, first = 0) {
  if (!splats.count) return;
  if (splats.shBands !== still.shBands) throw new Error("the splats of this movement are not all of one kind");
  put(buffers[0], splats.position, first * 12);
  put(buffers[1], splats.geometric, first * 32);
  const have = splats.color.length / splats.count;
  if (have === colourWidth) return put(buffers[2], splats.color, first * colourWidth * 4);
  const rows = new Float32Array(splats.count * colourWidth);
  for (let i = 0; i < splats.count; i++) {
    rows.set(splats.color.subarray(i * have, i * have + 3), i * colourWidth);
    for (let c = 0; c < 3; c++) rows.set(splats.color.subarray(i * have + 3 + c * ((have - 3) / 3), i * have + 3 + c * ((have - 3) / 3) + sh), i * colourWidth + 3 + c * sh);
  }
  put(buffers[2], rows, first * colourWidth * 4);
}
if (!about.moments) load(still);
if (rig && !about.moments) put(buffers[3], new Uint32Array(rig, start + T * K * 32, still.count * 2));

/** A scene in which every frame has splats of its own beside those that are always there: only these are on the card. */
const rows = about.moments && Array.from({ length: T + 1 }, () => []);
if (rows) new Uint16Array(rig, start, still.count * 4).forEach((frame, i) => i % 4 || rows[frame].push(i >> 2));
function pick(which) {
  const some = { count: which.length, shBands: still.shBands };
  for (const layer of ["position", "geometric", "color"]) {
    const from = still[layer], width = from.length / still.count, to = new Float32Array(which.length * width);
    for (let i = 0; i < which.length; i++) for (let k = 0; k < width; k++) to[i * width + k] = from[which[i] * width + k];
    some[layer] = to;
  }
  return some;
}
if (rows) load(pick(rows[0]));
let there = -1;
function setMoment(at) {
  const frame = Math.min(Math.max(Math.floor(at + 1e-6), 0), T - 1);
  if (frame !== there) {
    load(pick(rows[frame + 1]), rows[0].length);
    pose[8 * K] = rows[0].length + rows[frame + 1].length;
    there = frame;
  }
  put(buffers[4], pose);
}

const names = ["place", "shape", "colour", "tie", "nodes"];
const renderer = new GaussianRenderer(device, {
  wgsl: shader(sh, still.model === "antialiased", Boolean(rig) && !about.moments),
  bindings: () => names.map((name) => new BindStorageBufferFormat(name, SHADERSTAGE_COMPUTE, true)),
  parts: [{ count: most, bind: (compute) => names.forEach((name, i) => compute.setParameter(name, buffers[i])) }],
}, { projection: "pinhole", width, height, background: plan.background });
await renderer.prepare();

/** Set the nodes to a moment between two of the movement's frames, as pose in stages/movelib.py does. */
const pose = new Float32Array((2 * K + 1) * 4);
pose[8 * K] = still.count;
function setPose(at) {
  const t = Math.min(Math.max(at, 0), T - 1), a = Math.min(Math.floor(t), Math.max(T - 2, 0)), u = t - a, b = Math.min(a + 1, T - 1);
  for (let k = 0; k < K; k++) {
    const i = 8 * (a * K + k), j = 8 * (b * K + k);
    const near = numbers[i] * numbers[j] + numbers[i + 1] * numbers[j + 1] + numbers[i + 2] * numbers[j + 2] + numbers[i + 3] * numbers[j + 3] < 0 ? -u : u;
    let size = 0;
    for (let n = 0; n < 8; n++) {
      const v = (1 - u) * numbers[i + n] + near * numbers[j + n];
      pose[8 * k + n] = v;
      if (n < 4) size += v * v;
    }
    size = Math.sqrt(size) || 1;
    for (let n = 0; n < 8; n++) pose[8 * k + n] /= size;
  }
  put(buffers[4], pose);
}

let shown = 0;
async function showPart(at) {
  const which = Math.min(Math.max(Math.round(at), 0), T - 1);
  if (which !== shown) {
    const next = await read(unpacked(which), "spz");
    load(next);
    pose[8 * K] = next.count;
    shown = which;
  }
  put(buffers[4], pose);
}

// The files have y pointing down, the camera is given with y up.
const point = ([x, y, z]) => new Vec3(-x, -y, z);
const mix = (a, b, u) => a.map((v, i) => v + (b[i] - v) * u);
function camera(at) {
  const t = Math.min(Math.max(at, 0), plan.track.length - 1), i = Math.min(Math.floor(t), Math.max(plan.track.length - 2, 0));
  const a = plan.track[i], b = plan.track[Math.min(i + 1, plan.track.length - 1)], u = plan.cuts?.includes(i) ? Math.round(t - i) : t - i;
  const fov = a.fov + (b.fov - a.fov) * u;
  return { projection: "pinhole", position: point(mix(a.position, b.position, u)), target: point(mix(a.target, b.target, u)), up: new Vec3(0, -1, 0),
    fovY: (fov * Math.PI) / 180, width, height, near: plan.near };
}

/** Saved with little packing: these pictures live only until the video is made, and packing them well takes longer than drawing them. */
const pack = promisify(deflate);
async function save(name, pixels) {
  const row = width * 4, lines = Buffer.alloc((row + 1) * height);
  for (let y = 0; y < height; y++) {
    const to = y * (row + 1) + 1, from = y * row;
    lines[to - 1] = 1; // each number as its difference from the pixel to the left
    for (let x = 0; x < row; x++) lines[to + x] = pixels[from + x] - (x < 4 ? 0 : pixels[from + x - 4]);
  }
  const head = Buffer.alloc(13);
  head.writeUInt32BE(width, 0);
  head.writeUInt32BE(height, 4);
  head.set([8, 6, 0, 0, 0], 8);
  const part = (kind, data) => {
    const body = Buffer.concat([Buffer.from(kind, "latin1"), data]), size = Buffer.alloc(4), sum = Buffer.alloc(4);
    size.writeUInt32BE(data.length);
    sum.writeUInt32BE(crc32(body));
    return [size, body, sum];
  };
  const data = await pack(lines, { level: 1, strategy: constants.Z_RLE });
  await writeFile(name, Buffer.concat([Buffer.from("\x89PNG\r\n\x1a\n", "latin1"), ...part("IHDR", head), ...part("IDAT", data), ...part("IEND", Buffer.alloc(0))]));
}
const saving = [];
const frames = plan.track.length;
for (let f = 0; f < frames; f++) {
  const [from, middle, to] = plan.moments[f];
  if (!rig) await showPart(middle);
  else if (about.moments) setMoment(middle);
  else if (!plan.shutter) setPose(middle);
  const [open, close] = [Math.max(0, f - plan.shutter / 2), Math.min(frames - 1, f + plan.shutter / 2)];
  const { pixels } = await renderer.renderFrame({
    camera: (t) => {
      // Called right before each of the renders that a blurred frame is the mean of. That is so only while their number
      // is left open: with a fixed one all cameras are asked for first, and every render would show the last pose.
      if (!plan.shutter) return camera(f);
      if (rig && !about.moments) setPose(from + (to - from) * t);
      return camera(open + (close - open) * t);
    },
    motion: plan.shutter > 0, lens: false, maxSamples: 128,
  });
  if (saving.length > 3) await saving.shift();
  saving.push(save(`${plan.out}.${String(f).padStart(4, "0")}.png`, pixels.slice()));
}
await Promise.all(saving);
process.exit(0);
