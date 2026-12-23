import { PackedSplats, SplatSkinning, type SplatMesh } from "@sparkjsdev/spark";

/** motion/tracked.motion, written by stages/motion: how a few nodes move, and which of them every splat follows. */
export interface Motion {
  frames: number;
  nodes: number;
  splats: number;
  /** A scene in which every frame has splats of its own. It has no nodes: the first of a splat's four numbers is its frame, from 1, or 0 when it is always there. */
  moments?: boolean;
  fps: number;
  /** The box around the whole movement, in world axes. */
  size: [number, number, number];
  middle: [number, number, number];
  /** Eight numbers for every frame and node, and four for every splat, as SplatSkinning keeps them. */
  bones: Float32Array;
  joints: Uint16Array;
}

export async function readMotion(url: string): Promise<Motion> {
  const answer = await fetch(url);
  if (!answer.ok) throw new Error(`the movement could not be loaded (${answer.status})`);
  return parseMotion(await answer.arrayBuffer());
}

export function parseMotion(data: ArrayBuffer): Motion {
  if (data.byteLength < 12 || new TextDecoder().decode(new Uint8Array(data, 0, 8)) !== "SELMOVE1") throw new Error("this is not a movement");
  const start = 12 + new DataView(data).getUint32(8, true);
  const about = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 12, start - 12)));
  const numbers = about.frames * about.nodes * 8;
  if (data.byteLength !== start + 4 * numbers + 8 * about.splats) throw new Error("the movement is damaged");
  return { ...about, bones: new Float32Array(data, start, numbers), joints: new Uint16Array(data, start + 4 * numbers, 4 * about.splats) };
}

/** How long it takes in seconds. The last frame is shown as long as every other. */
export const lengthOf = (motion: Motion) => motion.frames / motion.fps;

/** What shows a splat as it is at a moment, in seconds from the start. */
export interface Mover {
  readonly motion: Motion;
  show(seconds: number): void;
  dispose(): void;
}
export function moverFor(mesh: SplatMesh, motion: Motion): Mover {
  // Which splat does what goes by their order in the file.
  if (mesh.numSplats !== motion.splats) throw new Error("the movement belongs to another version of this splat");
  return motion.moments ? new Swapper(mesh, motion) : new Bender(mesh, motion);
}

/** Shows what is always there and what belongs to one frame. The rest is not on the card: there may be millions, and all would be sorted. */
class Swapper implements Mover {
  private frame = -1;
  private rows: Uint32Array;
  /** Where in `rows` the splats of each frame begin; those that are always there come first. */
  private starts: number[] = [0];
  private shown: PackedSplats;

  constructor(private mesh: SplatMesh, readonly motion: Motion) {
    const whole = mesh.packedSplats!;
    const { splats, frames, joints } = motion;
    const sizes = new Array(frames + 1).fill(0);
    for (let i = 0; i < splats; i++) sizes[joints[4 * i]]++;
    for (const size of sizes) this.starts.push(this.starts.at(-1)! + size);
    const next = this.starts.slice();
    this.rows = new Uint32Array(4 * splats);
    const from = whole.packedArray!;
    for (let i = 0; i < splats; i++) {
      const to = 4 * next[joints[4 * i]]++;
      for (let k = 0; k < 4; k++) this.rows[to + k] = from[4 * i + k];
    }
    // Always as many: the places that a frame does not need stay empty.
    const most = sizes[0] + Math.max(...sizes.slice(1));
    const room = Math.ceil(most / 2048) * 2048; // whole rows of the texture
    this.shown = new PackedSplats({ packedArray: new Uint32Array(4 * room), numSplats: most, splatEncoding: whole.splatEncoding });
    this.shown.packedArray!.set(this.rows.subarray(0, 4 * sizes[0]));
    mesh.packedSplats = mesh.splats = this.shown;
    mesh.numSplats = most;
    whole.dispose();
    this.show(0);
    mesh.updateGenerator();
  }

  show(seconds: number) {
    const frame = Math.min(Math.max(Math.floor(seconds * this.motion.fps + 1e-6), 0), this.motion.frames - 1);
    if (frame === this.frame) return;
    this.frame = frame;
    const own = this.rows.subarray(4 * this.starts[frame + 1], 4 * this.starts[frame + 2]);
    const to = this.shown.packedArray!;
    to.set(own, 4 * this.starts[1]);
    to.fill(0, 4 * this.starts[1] + own.length);
    this.shown.needsUpdate = true;
    this.mesh.needsUpdate = true;
  }

  dispose() {} // the mesh ends the splats it holds
}

/** Moves the parts of a splat on the graphics card. */
class Bender implements Mover {
  private skinning: SplatSkinning;
  private frame = -1;

  constructor(private mesh: SplatMesh, readonly motion: Motion) {
    this.skinning = new SplatSkinning({ mesh, numSplats: motion.splats, numBones: motion.nodes });
    this.skinning.skinData.set(motion.joints);
    this.show(0);
    mesh.skinning = this.skinning;
    mesh.updateGenerator();
  }

  /** The pose at a moment, in seconds from the start. */
  show(seconds: number) {
    const { frames, nodes, fps, bones } = this.motion;
    const frame = Math.min(Math.max(seconds * fps, 0), frames - 1);
    if (frame === this.frame) return;
    this.frame = frame;
    const first = Math.min(Math.floor(frame), Math.max(frames - 2, 0));
    const share = frame - first;
    const a = first * nodes * 8;
    const b = Math.min(first + 1, frames - 1) * nodes * 8;
    // A node has four rows of four numbers; this kind of skinning uses the first two. A blended turn is too short:
    // all eight are divided by its length, or the node would count for less than its neighbours.
    const to = this.skinning.boneData;
    for (let k = 0; k < nodes; k++) {
      for (let i = 0; i < 8; i++) to[16 * k + i] = (1 - share) * bones[a + 8 * k + i] + share * bones[b + 8 * k + i];
      const length = Math.hypot(to[16 * k], to[16 * k + 1], to[16 * k + 2], to[16 * k + 3]) || 1;
      for (let i = 0; i < 8; i++) to[16 * k + i] /= length;
    }
    this.skinning.updateBones();
  }

  /** SplatMesh.dispose leaves these two alone. */
  dispose() {
    this.mesh.skinning = null;
    this.skinning.skinTexture.dispose();
    this.skinning.boneTexture.dispose();
  }
}
