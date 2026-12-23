import { SplatSkinning, type SplatMesh } from "@sparkjsdev/spark";

/** motion/tracked.motion, written by stages/motion: how a few nodes move, and which of them every splat follows. */
export interface Motion {
  frames: number;
  nodes: number;
  splats: number;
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

/** Moves a splat on the graphics card. */
export class Mover {
  private skinning: SplatSkinning;
  private frame = -1;

  constructor(private mesh: SplatMesh, readonly motion: Motion) {
    // Which splat follows which node goes by their order in the file.
    if (mesh.numSplats !== motion.splats) throw new Error("the movement belongs to another version of this splat");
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
