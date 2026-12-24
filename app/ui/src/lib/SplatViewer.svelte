<script lang="ts">
  import { onMount, untrack } from "svelte";
  import * as THREE from "three";
  import { OrbitControls } from "three/addons/controls/OrbitControls.js";
  import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
  import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
  import { lengthOf, moverFor, readMotion, type Mover } from "./motion";
  import { deleted, through, type About, type CameraKey, type Edit } from "./splat";

  let {
    job,
    url,
    about,
    motion = null,
    sound = null,
    points: cloudUrl = null,
    compare = null,
    edits = [],
    keys = [],
    asPhoto = false,
    onedits,
    onkeys,
  }: {
    /** Whose splat this is; camera positions that were not used yet stay with their job. */
    job: string;
    url: string;
    about: About | null;
    /** The file that says how it moves. Cuts are made on the still splat, so do not hand over `onedits` as well. */
    motion?: string | null;
    /** What is heard along with the movement, as long as it is. */
    sound?: string | null;
    /** The same place as coloured points, z up. */
    points?: string | null;
    /** Another splat, shown to the right of this one. */
    compare?: { url: string; about: About | null } | null;
    /** What was removed by hand so far. */
    edits?: Edit[];
    keys?: CameraKey[];
    /** Show it from where the photo was taken and without tools, to hold its pose against a video. */
    asPhoto?: boolean;
    /** Present when the splat can be changed. */
    onedits?: (edits: Edit[]) => void;
    /** Present when a video can be made from the saved positions; `seconds` is how long the movement takes, if there is one. */
    onkeys?: (keys: CameraKey[], seconds?: number) => void;
  } = $props();

  let host: HTMLDivElement;
  let loading = $state("");
  let failed = $state("");
  let count = $state(0);
  let tool = $state<"look" | "lasso" | "crop" | "camera">("look");
  let floor = $state(true);
  let light = $state(false);
  // Cuts made here and not applied yet, each with the splats it hid.
  let fresh = $state.raw<{ edit: Edit; hid: number[] }[]>([]);
  let outline = $state.raw<[number, number][]>([]);
  let crop = $state([0, 100, 0, 100, 0, 100]);
  let saved = $state.raw<CameraKey[]>([]);
  let playing = $state(false);
  // Coloured points in place of the splats.
  let asPoints = $state(false);
  let fetching = $state(false);
  let dots = $state(0);
  let dotSize = $state(2);
  // The movement: how long it is (0 for a still splat), where it is now, in seconds, and whether it runs.
  let length = $state(0);
  let moment = $state(0);
  let running = $state(false);
  let again = $state(true);
  // A scene that moves was filmed by a camera that may have moved too: it goes along until the user looks elsewhere.
  let scenic = $state(false);
  let along = $state(false);

  // A place is seen from inside: dragging turns the head, and keys, wheel or buttons walk.
  const inside = $derived(!!about?.path?.length);
  const ARM = 0.01; // how far before the eyes the point lies that OrbitControls turns around
  const STEPS: Record<string, [number, number, number]> = {
    KeyW: [0, 0, 1], ArrowUp: [0, 0, 1], KeyS: [0, 0, -1], ArrowDown: [0, 0, -1], KeyA: [-1, 0, 0], ArrowLeft: [-1, 0, 0],
    KeyD: [1, 0, 0], ArrowRight: [1, 0, 0], KeyE: [0, 1, 0], KeyQ: [0, -1, 0],
  };
  const held = new Set<string>();
  let hurry = false;

  let renderer: THREE.WebGLRenderer;
  let camera: THREE.PerspectiveCamera;
  let controls: OrbitControls;
  let grid: THREE.GridHelper;
  let frame: THREE.Box3Helper;
  const scene = new THREE.Scene();
  let mesh: SplatMesh | null = null;
  let mover: Mover | null = null;
  let other: SplatMesh | null = null;
  let cloud: THREE.Points<THREE.BufferGeometry, THREE.PointsMaterial> | null = null;
  let points = new Float32Array(0);
  let gone = new Uint8Array(0);
  let opacities = new Float32Array(0);
  let box = new THREE.Box3();
  let ready = $state(false);

  // Every news of any job hands over a new list; only one that differs may replace positions that are not used yet.
  const given = $derived(JSON.stringify([job, keys]));
  $effect(() => {
    playing = false; // the path being played may be gone
    saved = JSON.parse(given)[1];
  });

  onMount(() => {
    renderer = new THREE.WebGLRenderer({ antialias: false, alpha: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    host.prepend(renderer.domElement);
    camera = new THREE.PerspectiveCamera(35, 1, 0.001, 1000);
    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.addEventListener("start", () => (along = false));
    grid = new THREE.GridHelper(1, 10, 0x55557a, 0x2f2f45);
    frame = new THREE.Box3Helper(new THREE.Box3(), 0xc9c4ff);
    frame.visible = false;
    const spark = new SparkRenderer({ renderer });
    scene.add(spark, grid, frame);
    const fit = new ResizeObserver(() => {
      const { width, height } = host.getBoundingClientRect();
      if (!width || !height) return;
      renderer.setSize(width, height);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      if (asPhoto) likePhoto(); // the video beside it takes half the room
    });
    fit.observe(host);
    let last = 0;
    renderer.setAnimationLoop((now) => {
      // After a while in another tab it goes on where it was.
      if (running && !playing) goOn(Math.min(now - last, 100) / 1000);
      if (inside && !playing && held.size) walk(Math.min(now - last, 100) / 1000);
      last = now;
      if (!playing) controls.update();
      renderer.render(scene, camera);
    });
    const down = (e: KeyboardEvent) => {
      const typing = e.target instanceof HTMLElement && !!e.target.closest("input, select, textarea, summary, [contenteditable]");
      if (!inside || typing || e.ctrlKey || e.metaKey || e.altKey || !STEPS[e.code]) return;
      e.preventDefault();
      along = false;
      held.add(e.code);
      hurry = e.shiftKey;
    };
    const up = (e: KeyboardEvent) => {
      held.delete(e.code);
      hurry = e.shiftKey;
    };
    const stop = () => held.clear();
    const wheel = (e: WheelEvent) => {
      if (!inside || playing || tool === "lasso") return;
      e.preventDefault();
      along = false;
      const ahead = camera.getWorldDirection(new THREE.Vector3());
      shift(ahead.multiplyScalar(-Math.sign(e.deltaY) * 0.25));
    };
    addEventListener("keydown", down);
    addEventListener("keyup", up);
    addEventListener("blur", stop);
    host.addEventListener("wheel", wheel, { passive: false });
    ready = true;
    return () => {
      playing = false;
      removeEventListener("keydown", down);
      removeEventListener("keyup", up);
      removeEventListener("blur", stop);
      host.removeEventListener("wheel", wheel);
      fit.disconnect();
      renderer.setAnimationLoop(null);
      mesh?.dispose();
      other?.dispose();
      controls.dispose();
      spark.dispose(); // ends its sorting worker
      renderer.dispose();
    };
  });

  function load(from: string): SplatMesh {
    const made = new SplatMesh({ url: from });
    made.quaternion.set(0, 0, 1, 0); // the file has y pointing down; half a turn around z puts it upright (as in stages/splatlib.py)
    return made;
  }

  // A new splat, or the same one made again.
  $effect(() => {
    if (!ready) return;
    const from = url;
    const moves = motion;
    let stopped = false;
    let own: Mover | null = null;
    loading = "Loading the splat…";
    failed = "";
    fresh = [];
    outline = [];
    length = moment = 0;
    running = playing = scenic = along = false;
    const next = load(from);
    Promise.all([next.initialized, moves ? readMotion(moves) : null]).then(
      ([, movement]) => {
        if (stopped) return;
        if (movement) {
          mover = own = moverFor(next, movement);
          length = lengthOf(movement);
          scenic = along = !!movement.moments && inside;
          // Nothing begins to talk by itself.
          running = !sound && !matchMedia("(prefers-reduced-motion: reduce)").matches;
        }
        mesh = next;
        next.visible = !cloud;
        scene.add(next);
        count = next.numSplats;
        points = new Float32Array(3 * count);
        opacities = new Float32Array(count);
        gone = new Uint8Array(count);
        next.forEachSplat((i, c, _s, _q, opacity) => {
          points.set([-c.x, -c.y, c.z], 3 * i);
          opacities[i] = opacity;
        });
        measure();
        if (other) other.position.x = apart();
        loading = "";
        if (inside) floor = false; // it has one of its own
        controls.enableZoom = controls.enablePan = !inside;
        controls.rotateSpeed = inside ? -0.35 : 1;
        if (!inside && camera.fov !== 35) {
          camera.fov = 35;
          camera.updateProjectionMatrix();
        }
        home();
      },
    ).catch((error: unknown) => { // also when the movement does not fit the splat
      if (stopped) return;
      loading = "";
      failed = `The splat could not be shown: ${error instanceof Error ? error.message : String(error)}`;
    });
    return () => {
      stopped = true;
      scene.remove(next);
      if (mesh === next) mesh = null;
      if (mover === own) mover = null;
      own?.dispose();
      next.initialized.then(() => next.dispose(), () => {});
    };
  });

  // They are loaded when they are first asked for, and show in place of the splat.
  $effect(() => {
    if (!cloudUrl) asPoints = false;
  });
  const points3d = $derived(asPoints ? cloudUrl : null);
  $effect(() => {
    if (!ready || !points3d) return;
    let stopped = false;
    fetching = true;
    new PLYLoader().loadAsync(points3d).then(
      (shape) => {
        if (stopped) return shape.dispose();
        cloud = new THREE.Points(shape, new THREE.PointsMaterial({ size: untrack(() => dotSize), sizeAttenuation: false, vertexColors: true }));
        cloud.rotation.x = -Math.PI / 2; // the file has z pointing up
        scene.add(cloud);
        dots = shape.getAttribute("position").count;
        fetching = false;
        if (mesh) mesh.visible = false;
      },
      () => {
        if (stopped) return;
        fetching = asPoints = false;
        failed = "The points could not be shown. The splat is still there.";
      },
    );
    return () => {
      stopped = true;
      fetching = false;
      dots = 0;
      if (mesh) mesh.visible = true;
      if (!cloud) return;
      scene.remove(cloud);
      cloud.geometry.dispose();
      cloud.material.dispose();
      cloud = null;
    };
  });
  $effect(() => {
    const size = dotSize * (ready ? renderer.getPixelRatio() : 1);
    if (dots && cloud) cloud.material.size = size;
  });

  /** How far beside this splat the other one stands; it stays still, so only this one needs room to move. */
  function apart() {
    const size = (mover?.motion ?? about)?.size;
    return 1.15 * Math.max(size?.[0] ?? 1, compare?.about?.size[0] ?? 1, size?.[2] ?? 1);
  }
  $effect(() => {
    if (!ready || !compare) return;
    let stopped = false;
    const next = load(compare.url);
    next.position.x = apart();
    next.initialized.then(() => {
      if (stopped) return;
      other = next;
      scene.add(next);
      home();
    }, () => {});
    return () => {
      stopped = true;
      scene.remove(next);
      if (other === next) other = null;
      next.initialized.then(() => next.dispose(), () => {});
      home();
    };
  });

  $effect(() => {
    if (!ready) return;
    grid.visible = floor;
  });
  $effect(() => {
    if (!ready) return;
    controls.enabled = tool !== "lasso" && !playing;
    frame.visible = tool === "crop";
    frame.box.copy(cropBox());
  });

  /** The box around the splat: from its description, or from its splats for lack of one. */
  function measure() {
    // Room for the whole movement, so that nothing leaves the picture on the way.
    const shape = mover?.motion ?? about;
    if (shape) {
      const half = new THREE.Vector3(...shape.size).multiplyScalar(0.5);
      const middle = new THREE.Vector3(...shape.middle);
      box = new THREE.Box3(middle.clone().sub(half), middle.clone().add(half));
    } else box.setFromArray(points);
    const reach = Math.max(...box.getSize(new THREE.Vector3()).toArray(), 1e-6);
    grid.scale.setScalar(reach * 2);
    // The floor stays under the still splat, even when a foot goes below it.
    grid.position.set((box.min.x + box.max.x) / 2, about ? about.middle[1] - about.size[1] / 2 : box.min.y, (box.min.z + box.max.z) / 2);
    camera.near = inside ? 0.05 : reach / 500; // as in stages/render/run.py
    camera.far = reach * 100;
    camera.updateProjectionMatrix();
  }

  function look(yaw: number, pitch: number, zoom = 1) {
    if (!mesh) return;
    const size = box.getSize(new THREE.Vector3());
    const target = box.getCenter(new THREE.Vector3());
    let radius = size.length() / 2;
    if (other) {
      target.x += other.position.x / 2;
      radius += other.position.x / 2;
    }
    const half = Math.min(Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)), Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect);
    const distance = (radius / Math.sin(Math.atan(half))) * zoom;
    const [y, p] = [THREE.MathUtils.degToRad(yaw), THREE.MathUtils.degToRad(pitch)];
    camera.position.set(Math.sin(y) * Math.cos(p), Math.sin(p), Math.cos(y) * Math.cos(p)).multiplyScalar(distance).add(target);
    controls.target.copy(target);
    controls.update();
  }
  const home = () => (inside ? stand(about!.path![0]) : look(0, 8, 0.95));

  /** In a place: be where this camera was, and look around from there. */
  function stand(key: CameraKey) {
    show(key);
    settle();
  }
  function settle() {
    if (!inside) return;
    controls.target.copy(camera.position).addScaledVector(camera.getWorldDirection(new THREE.Vector3()), ARM);
    controls.update();
  }
  function shift(by: THREE.Vector3) {
    camera.position.add(by);
    controls.target.add(by);
  }
  function walk(seconds: number) {
    const ahead = camera.getWorldDirection(new THREE.Vector3()).setY(0).normalize();
    const side = new THREE.Vector3(-ahead.z, 0, ahead.x);
    const by = new THREE.Vector3();
    for (const key of held) {
      const [x, y, z] = STEPS[key];
      by.addScaledVector(side, x).addScaledVector(ahead, z).add(new THREE.Vector3(0, y, 0));
    }
    if (by.lengthSq()) shift(by.normalize().multiplyScalar(seconds * (hurry ? 4 : 1.4)));
  }
  const likePhoto = () => look(about?.camera?.yaw ?? 0, about?.camera?.pitch ?? 0);

  $effect(() => {
    if (asPhoto && count && !loading && !failed) untrack(likePhoto);
  });

  // ---- the movement ----

  function goTo(seconds: number) {
    moment = seconds;
    mover?.show(seconds);
    if (along && !playing) stand(through(about!.path!, seconds / length));
  }
  // The sound leads: the movement is shown for the moment that is heard.
  let voice = $state<HTMLAudioElement | null>(null);
  const heard = $derived(!!sound && running && !playing);
  $effect(() => {
    if (!voice) return;
    if (!heard) return voice.pause();
    const own = voice;
    own.currentTime = Math.min(untrack(() => moment), own.duration || Infinity);
    // Without it the movement still runs: a browser may refuse, or the file may be gone.
    own.play().catch(() => {});
  });
  function goOn(seconds: number) {
    if (voice && !voice.paused && !voice.ended && voice.currentTime > 0) return goTo(Math.min(voice.currentTime, length));
    const next = moment + seconds;
    if (next < length) goTo(next);
    else if (again) {
      goTo(next % length);
      if (voice) {
        voice.currentTime = moment;
        voice.play().catch(() => {});
      }
    }
    else {
      goTo(length);
      running = false;
    }
  }
  function run() {
    if (!running && moment >= length) goTo(0);
    running = !running;
  }

  // ---- removing parts ----

  /** From the axes of the unfinished splat, in which cuts are kept, to those on screen. */
  const placed = () => (about ? new THREE.Matrix4().fromArray(about.matrix) : new THREE.Matrix4());

  function hide(edit: Edit, onScreen: Edit) {
    if (!mesh?.packedSplats) return;
    const hid: number[] = [];
    deleted(points, onScreen).forEach((out, i) => {
      if (out && !gone[i]) hid.push(i);
    });
    if (!hid.length) return;
    paint(hid, true);
    fresh = [...fresh, { edit, hid }];
  }
  function paint(which: number[], out: boolean) {
    const splats = mesh?.packedSplats;
    if (!splats) return;
    for (const i of which) {
      gone[i] = out ? 1 : 0;
      const s = splats.getSplat(i);
      splats.setSplat(i, s.center, s.scales, s.quaternion, out ? 0 : opacities[i], s.color);
    }
    splats.needsUpdate = true;
    mesh!.needsUpdate = true;
  }
  function undo() {
    const last = fresh.at(-1);
    if (!last) return;
    paint(last.hid, false);
    fresh = fresh.slice(0, -1);
  }

  const cut = $derived(fresh.reduce((n, f) => n + f.hid.length, 0));

  const at = (e: PointerEvent): [number, number] => {
    const r = host.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2];
  };
  function lassoMove(e: PointerEvent) {
    if (!outline.length) return;
    const [x, y] = at(e);
    const [px, py] = outline[outline.length - 1];
    if (Math.hypot(x - px, y - py) > 0.008 && outline.length < 1500) outline = [...outline, [x, y]];
  }
  function lassoEnd() {
    if (outline.length >= 3) {
      camera.updateMatrixWorld();
      const view = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
      const shape = outline.map(([x, y]) => [+x.toFixed(4), +y.toFixed(4)] as [number, number]);
      hide({ op: "lasso", matrix: view.clone().multiply(placed()).toArray(), outline: shape }, { op: "lasso", matrix: view.toArray(), outline: shape });
    }
    outline = [];
  }

  function cropBox(): THREE.Box3 {
    const [l, r, b, t, k, f] = crop;
    if (!count) return new THREE.Box3(new THREE.Vector3(), new THREE.Vector3());
    // A little larger than the splat at the ends of the sliders, so that nothing is cut there.
    const size = box.getSize(new THREE.Vector3()).multiplyScalar(1.1);
    const low = box.getCenter(new THREE.Vector3()).addScaledVector(size, -0.5);
    const spot = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z).multiplyScalar(0.01).multiply(size).add(low);
    return new THREE.Box3(spot(l, b, k), spot(r, t, f));
  }
  function applyCrop() {
    const kept = cropBox();
    const into = new THREE.Matrix4()
      .compose(kept.getCenter(new THREE.Vector3()), new THREE.Quaternion(), kept.getSize(new THREE.Vector3()).multiplyScalar(0.5))
      .invert();
    hide({ op: "box", matrix: into.clone().multiply(placed()).toArray() }, { op: "box", matrix: into.toArray() });
    crop = [0, 100, 0, 100, 0, 100];
  }
  const SIDES = ["Left", "Right", "Bottom", "Top", "Back", "Front"];
  function slide(i: number, value: number) {
    const next = [...crop];
    // The two ends of one direction never meet.
    next[i] = i % 2 ? Math.max(value, next[i - 1] + 2) : Math.min(value, next[i + 1] - 2);
    crop = next;
  }

  // ---- camera positions ----

  const round = (v: THREE.Vector3) => v.toArray().map((n) => +n.toFixed(5)) as [number, number, number];
  function keep() {
    const target = inside ? camera.position.clone().addScaledVector(camera.getWorldDirection(new THREE.Vector3()), 2) : controls.target;
    saved = [...saved, { position: round(camera.position), target: round(target), fov: camera.fov }];
  }
  function show(key: CameraKey) {
    camera.position.fromArray(key.position);
    controls.target.fromArray(key.target);
    camera.fov = key.fov;
    camera.updateProjectionMatrix();
    camera.lookAt(controls.target);
  }
  function play(keys = saved) {
    playing = true;
    const began = performance.now();
    // The camera of a moving splat takes as long as the movement, as in the video (stages/render/run.py).
    const takes = length ? 1000 * length : (keys === saved ? 1500 : 700) * (keys.length - 1);
    const step = (now: number) => {
      if (!playing) return;
      const t = Math.min(1, Math.max(0, now - began) / takes);
      show(through(keys, t));
      if (length) goTo(t * length);
      if (t < 1) requestAnimationFrame(step);
      else {
        playing = false;
        settle();
      }
    };
    requestAnimationFrame(step);
  }
  const keysChanged = $derived(JSON.stringify([job, saved]) !== given);

  export function snapshot(name: string) {
    const hidden = [grid.visible, frame.visible];
    grid.visible = frame.visible = false;
    renderer.render(scene, camera);
    const link = document.createElement("a");
    link.download = `${name}.png`;
    link.href = renderer.domElement.toDataURL("image/png");
    link.click();
    [grid.visible, frame.visible] = hidden;
  }

  const TOOLS = $derived([
    { key: "look", label: "Look", show: true },
    { key: "lasso", label: "Remove", show: !asPhoto && !!onedits && !compare && !asPoints },
    { key: "crop", label: "Crop", show: !asPhoto && !!onedits && !compare && !asPoints },
    { key: "camera", label: "Camera path", show: !asPhoto && !!onkeys && !compare },
  ] as const);
  $effect(() => {
    if (!TOOLS.find((t) => t.key === tool)?.show) tool = "look";
  });
</script>

<div class="viewer" class:light class:posed={asPhoto} bind:this={host} data-splats={count} data-points={dots} data-loaded={!loading && !failed}>
  {#if tool === "lasso"}
    <!-- svelte-ignore a11y_no_static_element_interactions -->
    <div
      class="draw"
      onpointerdown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        outline = [at(e)];
      }}
      onpointermove={lassoMove}
      onpointerup={lassoEnd}
      onpointercancel={() => (outline = [])}
    >
      <svg viewBox="-1 -1 2 2" preserveAspectRatio="none"><polygon points={outline.map(([x, y]) => `${x},${-y}`).join(" ")} /></svg>
    </div>
  {/if}

  <div class="tools">
    {#each TOOLS.filter((t) => t.show && !asPhoto) as t (t.key)}
      <button type="button" class:on={tool === t.key} aria-pressed={tool === t.key} onclick={() => (tool = t.key)}>{t.label}</button>
    {/each}
  </div>
  <div class="views">
    {#if cloudUrl && !asPhoto}
      <button type="button" class:on={asPoints} aria-pressed={asPoints} title="Shows the surfaces as coloured points" onclick={() => (asPoints = !asPoints)}>Points</button>
      {#if asPoints}<button type="button" title="How large the points are" aria-label={`Size of the points: ${dotSize}`} onclick={() => (dotSize = (dotSize % 4) + 1)}>Size {dotSize}</button>{/if}
    {/if}
    {#if about?.camera}<button type="button" title="From where the photo was taken" onclick={() => look(about.camera!.yaw, about.camera!.pitch)}>As in the photo</button>{/if}
    {#if inside}
      <button type="button" title="Where the first picture was taken" onclick={home}>Start</button>
      {#if about!.path!.length > 1 && !scenic}<button type="button" class:on={playing} title="Along the way your pictures were taken" onclick={() => { if (playing) { playing = false; settle(); } else play(about!.path!); }}>{playing ? "Stop" : "Walk through"}</button>{/if}
      {#each [["KeyW", "Forwards"], ["KeyS", "Backwards"]] as [key, label] (key)}
        <button type="button" class="step" onpointerdown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); along = false; held.add(key); }} onpointerup={() => held.delete(key)} onpointercancel={() => held.delete(key)}>{label}</button>
      {/each}
    {:else}
      <button type="button" onclick={home}>Front</button>
      <button type="button" onclick={() => look(180, 8)}>Back</button>
    {/if}
    <button type="button" class:on={floor} aria-pressed={floor} onclick={() => (floor = !floor)}>Floor</button>
    <button type="button" class:on={light} aria-pressed={light} title="Dark splats are easier to see on a light background" onclick={() => (light = !light)}>Light</button>
  </div>

  {#if tool === "lasso"}
    <p class="hint">Draw around what should go. It goes right through: what lies behind is removed too.</p>
  {:else if tool === "crop"}
    <div class="panel">
      {#each SIDES as side, i (side)}
        <label><span>{side}</span><input type="range" min="0" max="100" step="0.5" value={crop[i]} oninput={(e) => { slide(i, +e.currentTarget.value); e.currentTarget.value = String(crop[i]); }} /></label>
      {/each}
      <button type="button" disabled={crop.every((v, i) => v === (i % 2 ? 100 : 0))} onclick={applyCrop}>Cut away what is outside</button>
    </div>
  {:else if tool === "camera"}
    <div class="panel">
      <p>Look at the splat as the video should show it, save that position, and go on to the next.</p>
      {#if saved.length}
        <ol>
          {#each saved as key, i (i)}
            <li>
              <button type="button" class="link" onclick={() => stand(key)}>Position {i + 1}</button>
              <button type="button" class="link" aria-label={`Remove position ${i + 1}`} onclick={() => (saved = saved.filter((_, j) => j !== i))}>Remove</button>
            </li>
          {/each}
        </ol>
      {/if}
      <div class="row">
        <button type="button" onclick={keep}>Save this position</button>
        <button type="button" disabled={saved.length < 2} onclick={() => { if (playing) { playing = false; settle(); } else play(); }}>{playing ? "Stop" : "Play"}</button>
        <button type="button" class="primary" disabled={saved.length < 2} onclick={() => onkeys?.(saved, length ? +length.toFixed(1) : undefined)}>{keysChanged ? "Make the video" : "Make it again"}</button>
      </div>
    </div>
  {/if}

  {#if length}
    <div class="player">
      {#if sound}<audio bind:this={voice} src={sound} preload="auto"></audio>{/if}
      <button type="button" disabled={playing} onclick={run}>{running ? "Pause" : "Play"}</button>
      <input type="range" min="0" max={length} step="any" value={moment} disabled={playing} aria-label="Moment" aria-valuetext={`${moment.toFixed(1)} seconds`}
        oninput={(e) => { running = false; goTo(+e.currentTarget.value); }} />
      <span>{moment.toFixed(1)} / {length.toFixed(1)} s</span>
      <button type="button" class:on={again} aria-pressed={again} title="Start over at the end" onclick={() => (again = !again)}>Repeat</button>
      {#if scenic}<button type="button" class:on={along} aria-pressed={along} disabled={playing} title="See it from where it was filmed" onclick={() => { along = !along; goTo(moment); }}>As filmed</button>{/if}
    </div>
  {/if}

  {#if fresh.length}
    <div class="pending">
      <span>{cut < count ? `${cut.toLocaleString("en")} splats removed` : "Nothing would be left"}</span>
      <button type="button" onclick={undo}>Undo</button>
      <button type="button" class="primary" disabled={cut >= count} onclick={() => onedits?.([...edits, ...fresh.map((f) => f.edit)])}>Apply</button>
    </div>
  {:else if edits.length && onedits && (tool === "lasso" || tool === "crop")}
    <div class="pending">
      <span>{edits.length === 1 ? "1 earlier cut" : `${edits.length} earlier cuts`}</span>
      <button type="button" onclick={() => onedits?.(edits.slice(0, -1))}>Take back the last</button>
      <button type="button" onclick={() => onedits?.([])}>Take back all</button>
    </div>
  {/if}

  {#if inside && !length && !loading && !failed && tool === "look"}<p class="keys">Drag to look around. Walk with W A S D or the arrows, up and down with E and Q, faster with Shift.</p>{/if}
  {#if loading}<p class="state" role="status">{loading}</p>{/if}
  {#if failed}<p class="state bad" role="alert">{failed}</p>{/if}
  {#if fetching}<p class="state" role="status">Loading the points…</p>{/if}
  {#if count && !loading}<p class="count">{dots ? `${dots.toLocaleString("en")} points` : `${count.toLocaleString("en")} splats`}</p>{/if}
</div>

<style>
  .viewer {
    position: relative;
    width: 100%;
    height: 100%;
    min-height: 320px;
    overflow: hidden;
    border-radius: var(--radius);
    background: radial-gradient(circle at 50% 40%, #232338, #12121b 75%);
  }
  .viewer.light {
    background: radial-gradient(circle at 50% 40%, #f4f3fa, #c6c5d6 80%);
  }
  .viewer :global(canvas) {
    position: absolute;
    inset: 0;
    display: block;
    touch-action: none;
  }
  .draw,
  .draw svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    cursor: crosshair;
    touch-action: none;
  }
  .draw polygon {
    fill: rgb(255 120 110 / 0.25);
    stroke: #ff9c92;
    stroke-width: 2px;
    vector-effect: non-scaling-stroke;
  }
  .tools,
  .views {
    position: absolute;
    top: 0.6rem;
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem;
    font-size: 0.84rem;
  }
  .tools {
    left: 0.6rem;
  }
  .views {
    right: 0.6rem;
    justify-content: flex-end;
    /* Beside the tools on the left, which keep to one line. */
    max-width: max(7.5rem, calc(100% - 22rem));
  }
  button.on {
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--accent);
  }
  .panel,
  .hint {
    position: absolute;
    left: 0.6rem;
    top: 3.2rem;
    width: 17rem;
    max-width: calc(100% - 1.2rem);
    margin: 0;
    padding: 0.6rem 0.75rem;
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: var(--panel);
    font-size: 0.82rem;
  }
  .hint {
    pointer-events: none;
  }
  .panel p {
    margin: 0 0 0.5rem;
  }
  .panel label {
    display: grid;
    grid-template-columns: 4rem minmax(0, 1fr);
    align-items: center;
    margin-bottom: 0.25rem;
  }
  .panel ol {
    max-height: 9rem;
    margin: 0 0 0.5rem;
    padding: 0;
    overflow-y: auto;
    list-style: none;
  }
  .panel li {
    display: flex;
    justify-content: space-between;
  }
  .row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
  }
  .pending {
    position: absolute;
    bottom: 0.6rem;
    left: 50%;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: center;
    gap: 0.5rem;
    padding: 0.5rem 0.75rem;
    transform: translateX(-50%);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: var(--panel);
    font-size: 0.84rem;
  }
  .player {
    position: absolute;
    bottom: 0.6rem;
    left: 50%;
    display: flex;
    align-items: center;
    gap: 0.5rem;
    width: 26rem;
    max-width: calc(100% - 1.2rem);
    padding: 0.4rem 0.6rem;
    transform: translateX(-50%);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: var(--panel);
    font-size: 0.84rem;
  }
  .player input {
    flex: 1;
    min-width: 0;
  }
  .player span {
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }
  .player ~ .count {
    bottom: 3.8rem;
  }
  .posed .views {
    max-width: calc(100% - 1.2rem);
  }
  @media (max-width: 600px) {
    .tools {
      max-width: 43%;
    }
    .panel,
    .hint {
      top: 7.8rem;
    }
  }
  .state {
    position: absolute;
    inset: 45% 1rem auto;
    margin: 0;
    text-align: center;
  }
  .state.bad {
    color: #ff9c92;
  }
  .count {
    position: absolute;
    right: 0.75rem;
    bottom: 0.6rem;
    margin: 0;
    font-size: 0.75rem;
    color: var(--muted);
    pointer-events: none;
  }
  .step {
    touch-action: none;
    user-select: none;
  }
  .keys {
    position: absolute;
    left: 0.75rem;
    bottom: 0.6rem;
    max-width: calc(100% - 9rem);
    margin: 0;
    font-size: 0.75rem;
    color: #fff;
    text-shadow: 0 0 4px #000;
    pointer-events: none;
  }
  .light .count {
    color: #55556b;
  }
</style>
