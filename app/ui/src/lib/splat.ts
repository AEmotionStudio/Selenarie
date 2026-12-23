// What the finish and render stages (stages/finish/run.py, stages/render/run.py) and the viewer agree on.
// The arithmetic here has to give the same answer as theirs.

/** finish/splat.json. Everything is in world axes: x right, y up, z towards the viewer. */
export interface About {
  splats: number;
  size: [number, number, number];
  middle: [number, number, number];
  camera: { yaw: number; pitch: number } | null;
  /** Only a place has one: camera positions along the way its pictures were taken, in metres. */
  path?: CameraKey[];
  /** From the unfinished splat to the finished one, column by column. */
  matrix: number[];
}

/** One cut. A lasso removes what its outline covers in the view it was drawn in; a box keeps what is inside it. */
export interface Edit {
  op: "lasso" | "box";
  /** For a lasso to the picture (-1 to 1), for a box to a cube from -1 to 1; column by column. */
  matrix: number[];
  outline?: [number, number][];
}

export interface CameraKey {
  position: [number, number, number];
  target: [number, number, number];
  fov: number;
}

export function insideOutline(outline: [number, number][], x: number, y: number): boolean {
  let inside = false;
  for (let i = 0, j = outline.length - 1; i < outline.length; j = i++) {
    const [x1, y1] = outline[j];
    const [x2, y2] = outline[i];
    if (y1 > y !== y2 > y && x < ((x2 - x1) * (y - y1)) / (y2 - y1) + x1) inside = !inside;
  }
  return inside;
}

/** 1 for every splat that a cut removes. `points` holds x, y, z in turn. */
export function deleted(points: Float32Array, edit: Edit): Uint8Array {
  const m = edit.matrix;
  const out = new Uint8Array(points.length / 3);
  for (let i = 0; i < out.length; i++) {
    const x = points[3 * i], y = points[3 * i + 1], z = points[3 * i + 2];
    const px = m[0] * x + m[4] * y + m[8] * z + m[12];
    const py = m[1] * x + m[5] * y + m[9] * z + m[13];
    if (edit.op === "box") {
      const pz = m[2] * x + m[6] * y + m[10] * z + m[14];
      out[i] = Math.abs(px) <= 1 && Math.abs(py) <= 1 && Math.abs(pz) <= 1 ? 0 : 1;
    } else {
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];
      out[i] = w > 1e-9 && insideOutline(edit.outline ?? [], px / w, py / w) ? 1 : 0;
    }
  }
  return out;
}

/** The view at `t` (0 to 1) on a smooth path through the saved positions. */
export function through(keys: CameraKey[], t: number): CameraKey {
  const rows = keys.map((k) => [...k.position, ...k.target, k.fov]);
  const mirror = (a: number[], b: number[]) => a.map((v, i) => 2 * v - b[i]);
  const all = [mirror(rows[0], rows[1]), ...rows, mirror(rows[rows.length - 1], rows[rows.length - 2])];
  const x = Math.min(1, Math.max(0, t)) * (rows.length - 1);
  const i = Math.min(Math.floor(x), rows.length - 2);
  const u = x - i;
  const [a, b, c, d] = all.slice(i, i + 4);
  const v = b.map((_, k) => 0.5 * (2 * b[k] + (c[k] - a[k]) * u + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * u * u + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * u ** 3));
  return { position: [v[0], v[1], v[2]], target: [v[3], v[4], v[5]], fov: v[6] };
}

/** A list kept as text in a job's settings. */
export function readList<T>(text: unknown): T[] {
  try {
    const list = typeof text === "string" && text ? JSON.parse(text) : [];
    return Array.isArray(list) ? list : [];
  } catch {
    return [];
  }
}
