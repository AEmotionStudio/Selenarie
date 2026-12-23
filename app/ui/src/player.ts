// The page the export stage writes for a splat that moves: a viewer, the splat and its movement in one file, without internet.
// stages/export_moving.py puts this script and the data into stages/export/player.html.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import { lengthOf, moverFor, parseMotion } from "./lib/motion";
import { through, type CameraKey } from "./lib/splat";

const element = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

/** Data kept as text in the page; the text is dropped, since a phone has little memory. */
function taken(id: string): Uint8Array<ArrayBuffer> {
  const holder = element(id);
  const text = atob(holder.textContent!.trim());
  holder.remove();
  const bytes = new Uint8Array(text.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = text.charCodeAt(i);
  return bytes;
}
const unzipped = (data: Uint8Array<ArrayBuffer>) => new Response(new Blob([data]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();

async function start() {
  const motion = parseMotion(await unzipped(taken("motion")));
  const renderer = new THREE.WebGLRenderer({ antialias: false, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene();
  const mesh = new SplatMesh({ fileBytes: taken("splat"), fileName: "splat.spz" });
  mesh.quaternion.set(0, 0, 1, 0); // the file has y pointing down
  scene.add(new SparkRenderer({ renderer }), mesh);
  await mesh.initialized;
  const mover = moverFor(mesh, motion);
  // A scene is seen from where it was filmed, until somebody looks elsewhere.
  const way: CameraKey[] = JSON.parse(element("way").textContent!);
  let along = way.length > 1;
  const said = taken("sound");
  const voice = said.length ? new Audio(URL.createObjectURL(new Blob([said], { type: "audio/mp4" }))) : null;
  document.body.prepend(renderer.domElement);

  const reach = Math.max(...motion.size, 1e-6);
  const camera = new THREE.PerspectiveCamera(along ? way[0].fov : 35, 1, along ? 0.05 : reach / 500, reach * 100);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.addEventListener("start", () => (along = false));
  element("note").remove();
  element("player").hidden = false;
  const footer = document.querySelector("footer")!;
  const fit = () => {
    const height = Math.max(innerHeight - footer.offsetHeight, 1);
    renderer.setSize(innerWidth, height);
    camera.aspect = innerWidth / height;
    camera.updateProjectionMatrix();
  };
  addEventListener("resize", fit);
  fit();
  // From the front and a little above, far enough for the whole movement, as in the studio's own viewer.
  const half = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * Math.min(1, camera.aspect);
  const away = (0.475 * Math.hypot(...motion.size)) / Math.sin(Math.atan(half));
  controls.target.set(...motion.middle);
  camera.position.setFromSphericalCoords(away, THREE.MathUtils.degToRad(82), 0).add(controls.target);

  const button = element<HTMLButtonElement>("play");
  const bar = element<HTMLInputElement>("time");
  const clock = element("clock");
  const length = lengthOf(motion);
  bar.max = String(length);
  let running = false, moment = 0, last = 0;
  /** The sound leads; without it, where a browser cannot play it, the movement still runs. */
  const speak = () => {
    voice!.currentTime = moment;
    voice!.play().catch(() => {});
  };
  const run = (on: boolean) => {
    running = on;
    if (voice) {
      if (on) speak();
      else voice.pause();
    }
    button.textContent = on ? "Pause" : "Play";
  };
  const goTo = (seconds: number) => {
    moment = seconds;
    mover.show(seconds);
    if (along) {
      const key = through(way, seconds / length);
      camera.position.fromArray(key.position);
      controls.target.fromArray(key.target);
    }
    clock.textContent = `${seconds.toFixed(1)} / ${length.toFixed(1)} s`;
  };
  button.onclick = () => run(!running);
  bar.oninput = () => {
    run(false);
    goTo(+bar.value);
  };
  goTo(0);
  // Nothing begins to talk by itself, and browsers would not let it.
  run(!voice && !matchMedia("(prefers-reduced-motion: reduce)").matches);
  renderer.setAnimationLoop((now) => {
    // After a while in another tab it goes on where it was.
    if (running) {
      if (voice && !voice.paused && !voice.ended && voice.currentTime > 0) goTo(Math.min(voice.currentTime, length));
      else {
        const next = moment + Math.min(now - last, 100) / 1000;
        goTo(next % length);
        if (voice && next >= length) speak();
      }
      bar.value = String(moment);
    }
    last = now;
    controls.update();
    renderer.render(scene, camera);
  });
}

start().catch((error: unknown) => {
  element("note").textContent = `The splat could not be shown: ${error instanceof Error ? error.message : String(error)}`;
});
