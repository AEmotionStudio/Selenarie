<script lang="ts">
  import { onMount, setContext, untrack } from "svelte";
  import {
    bulkyOf,
    createJob,
    fileUrl,
    fitting,
    stops,
    formatBytes,
    getDisk,
    getDownload,
    getJobs,
    getModels,
    getPresets,
    getStages,
    laidOver,
    listen,
    photoOf,
    rerunJob,
    runs,
    slimAll,
    type Disk,
    type Download,
    type Job,
    type Manifest,
    type ModelList,
    FEWEST_TO_FIT,
    MOST_AT_ONCE,
    HEADS,
    isFilmed,
    isScene,
    MOST_OF_PLACE,
    MOST_PHOTOS,
    PEOPLE,
    SIDES,
    type Params,
    type Preset,
  } from "./lib/api";
  import Frame from "./lib/Frame.svelte";
  import logo from "./lib/logo.svg";
  import JobCard from "./lib/JobCard.svelte";
  import Settings from "./lib/Settings.svelte";
  import Models from "./lib/Models.svelte";
  import Move from "./lib/Move.svelte";
  import SplatViewer from "./lib/SplatViewer.svelte";
  import { readList, type About, type CameraKey, type Edit } from "./lib/splat";
  import { preview } from "./lib/preview";

  let stages = $state<Manifest[]>([]);
  let jobs = $state<Job[]>([]);
  let params = $state<Params>({});
  let presets = $state<Preset[]>([]);
  let presetName = $state("");
  const preset = $derived(presets.find((p) => p.name === presetName) ?? null);
  let photos = $state<File[]>([]);
  // A job starts from photos, from a description drawn into a picture first, from a video whose first frame is the photo,
  // or from a splat file.
  let source = $state<"photos" | "text" | "video" | "splat">("photos");
  let videoFile = $state<File | null>(null);
  let splatFile = $state<File | null>(null);
  let prompt = $state("");
  let photoSize = $state("");
  let viewer = $state<ReturnType<typeof SplatViewer> | null>(null);
  let disk = $state<Disk | null>(null);
  let confirmSlim = $state(false);
  let dragging = $state(false);
  let sending = $state(false);
  let problem = $state("");
  let lost = $state("");
  let cannot = $state("");
  let selectedId = $state<string | null>(null);
  let pick = $state<string | null>(null);
  let now = $state(Date.now());
  let review = $state(false);
  const canDescribe = $derived(stages.some((m) => m.name === "concept"));
  const canMove = $derived(stages.some((m) => m.name === "drive"));
  // What the server will set for a job from a video; the form and the check box go by it.
  const FROM_VIDEO: Params = { cutout: { image: "input/video.mp4" }, drive: { source: "video", video: "input/video.mp4" } };
  const PERSON_FROM_VIDEO: Params = { ...FROM_VIDEO, drive: { ...FROM_VIDEO.drive, follow: "skeleton" } };
  const HEAD_FROM_VIDEO: Params = { ...FROM_VIDEO, drive: { ...FROM_VIDEO.drive, follow: "face" } };
  // People have a model of their own, and so have heads that talk. Both take several photos of the same person.
  const splatModels = $derived(stages.find((m) => m.name === "splat")?.settings.find((s) => s.key === "model")?.choices ?? []);
  const canPeople = $derived(splatModels.includes(PEOPLE));
  const canHeads = $derived(splatModels.includes(HEADS));
  const asPerson = $derived(canPeople && source !== "splat" && params.splat?.model === PEOPLE);
  const asHead = $derived(canHeads && source !== "splat" && params.splat?.model === HEADS);
  // A place is made from many photos, or from a video of walking through it.
  let place = $state(false);
  const ONE_PHOTO = [["as it is", "As it is"], ["all around", "All around"], ["walk ahead", "Walk ahead"]] as const;
  const onePhoto = $derived((params.place?.one_photo as string | undefined) ?? "as it is");
  const few = $derived(source === "photos" && photos.length > 1 && photos.length < FEWEST_TO_FIT);
  const atOnce = $derived(few || params.place?.method === "at once");
  const canPlace = $derived(stages.some((m) => m.name === "place"));
  const asPlace = $derived(canPlace && place && (source === "photos" || source === "video"));
  // A person from a video is either made once and then moved, or made anew for each moment, clothes and hair included.
  const asFilmed = $derived(asPerson && canPlace && source === "video" && isFilmed(params));
  function chooseFilmed(on: boolean) {
    const { moving: _, filmed: __, ...place } = params.place ?? {};
    params = { ...params, place: on ? { ...place, moving: true, filmed: "person" } : place };
  }
  // From a video either the place as it is, or a few seconds of what happens there.
  const asScene = $derived(asPlace && source === "video" && isScene(params));
  function chooseScene(on: boolean) {
    const { moving: _, ...rest } = params.place ?? {};
    params = { ...params, place: on ? { ...rest, moving: true } : rest };
  }
  function choosePlace(on: boolean) {
    if (isFilmed(params)) chooseFilmed(false);
    if (on && (asPerson || asHead)) chooseModel(null);
    place = on;
  }
  /** For a person or a head; with null the usual model for things. */
  function chooseModel(model: typeof PEOPLE | typeof HEADS | null) {
    if (place) choosePlace(false);
    if (model !== PEOPLE && isFilmed(params)) chooseFilmed(false);
    const { model: _, ...rest } = params.splat ?? {};
    params = { ...params, splat: model ? { ...rest, model } : rest };
    drawSides(model === PEOPLE);
  }
  // Several photos of an object are one splat each, or together one splat of it.
  let together = $state(false);
  const canSides = $derived(splatModels.includes(SIDES));
  const severalObjects = $derived(canSides && source === "photos" && !asPerson && !asHead && !asPlace && photos.length > 1);
  const asSides = $derived(severalObjects && together);
  const most = $derived(asPlace ? MOST_OF_PLACE : MOST_PHOTOS);
  const tooMany = $derived((asPerson || asHead || asSides || asPlace) && source === "photos" && photos.length > most);
  // From one photo, the sides it does not show can be drawn first.
  const turnaround = $derived(stages.find((m) => m.name === "turnaround"));
  const mayDraw = $derived(asPerson && !asFilmed && !!turnaround && (source === "video" || photos.length < 2));
  const drawing = $derived(!!turnaround && runs(turnaround, params));
  function drawSides(on: boolean) {
    const { sides: _, ...rest } = params.turnaround ?? {};
    params = { ...params, turnaround: on ? { ...rest, sides: "around" } : rest };
  }
  // How something is filmed unless the user says otherwise: a room from inside, a head from the front. It is laid under
  // the user's own settings and never put among them, so nothing of it stays behind for something else.
  const way = $derived<Params>(
    asPlace ? { render: { move: "walk", seconds: 12, shape: asScene ? "as filmed" : "wide" } } : asFilmed ? { render: { shape: "tall" } } : asHead ? { render: { move: "swing" }, drive: { seconds: 20 } } : {},
  );
  // What is sent: with several photos of a person, or without a person, nothing is drawn.
  const asked = $derived.by((): Params => {
    const { turnaround, place: { moving, filmed: _, ...chosen } = {}, ...own } = params;
    const rest: Params = way.render ? { ...own, render: { ...way.render, ...own.render } } : own;
    // So many photos cannot be looked at at once, and the page no longer offers it.
    const { method, ...others } = chosen;
    const place = asPlace && source === "photos" && photos.length > MOST_AT_ONCE ? others : chosen;
    if (asFilmed) {
      const { splat: _, cutout: __, drive: ___, ...others } = rest;
      return { ...others, place: { ...place, moving, filmed: "person" } };
    }
    return { ...rest, ...(params.place ? { place: asScene ? { ...place, moving } : place } : {}), ...(mayDraw && turnaround ? { turnaround } : {}) };
  });
  const given = $derived<Params>(asFilmed ? { place: { walk: "input/walk.mp4" } } : asPlace ? { place: source === "video" ? { walk: "input/walk.mp4" } : { photos: "input/photos", from: photos.length === 1 ? "one" : "many", ...(few ? { method: "at once" } : photos.length > MOST_AT_ONCE ? { method: "fitted" } : {}) } } : source === "video" ? (asHead ? HEAD_FROM_VIDEO : asPerson ? PERSON_FROM_VIDEO : FROM_VIDEO) : asSides ? { splat: { model: SIDES } } : {});
  const kind = $derived(source === "splat" ? "import" : asPlace || asFilmed ? "place" : "object");
  const serving = $derived(stages.filter((m) => !m.kinds?.length || m.kinds.includes(kind)));
  // The check box names the first place the job will stop: the drawn picture only for a description.
  const pauseLabel = $derived(serving.find((m) => stops(m, laidOver(asked, given)) && (m.name === "concept" ? source === "text" : runs(m, laidOver(asked, given))))?.pause?.label ?? null);
  // The picture stage's switch and description are set by the server from the job; its other settings only matter for a description.
  // A still splat has no settings for moving: that comes when it is finished.
  const settingStages = $derived(
    (source === "text"
      ? serving.map((m) => (m.name === "concept" ? { ...m, settings: m.settings.filter((s) => s.key !== "enabled" && s.key !== "prompt") } : m))
      : serving.filter((m) => m.name !== "concept")
    ).filter((m) => m.name !== "turnaround" || mayDraw
    ).map((m) => (m.name === "drive" ? { ...m, settings: m.settings.filter((s) => s.key !== "follow") } : m)
    ).map((m) => (way[m.name] ? { ...m, settings: m.settings.map((s) => (way[m.name][s.key] !== undefined ? { ...s, default: way[m.name][s.key] } : s)) } : m)
    ).map((m) => (asSides && m.name === "splat" ? { ...m, settings: m.settings.filter((s) => s.key !== "model") } : m)
    ).flatMap((m) => ((m.switch || m.with) && !runs(m, laidOver(asked, given)) ? [] : [fitting(m, laidOver(asked, given))])),
  );
  const ready = $derived(source === "text" ? prompt.trim().length > 0 : source === "splat" ? !!splatFile : source === "video" ? !!videoFile : photos.length > 0 && !tooMany);

  const isImage = (file: File) => /^image\/(png|jpeg|webp)$/.test(file.type);
  const selected = $derived(jobs.find((j) => j.id === selectedId) ?? null);

  const finishedFile = (job: Job, stage: string, key: string) => {
    const state = job.stages[stage];
    return state?.status === "done" || state?.status === "review" ? state.outputs[key] : undefined;
  };
  // What the selected job can show, the most finished first. What each file is, its stage.toml says.
  const available = $derived.by(() => {
    if (!selected) return [];
    const found: { key: string; label: string; file: string; kind: "splat" | "video" | "image"; tip: string; old: boolean; made: number; motion?: string; sound?: string }[] = [];
    for (const m of [...stages].reverse()) {
      for (const o of m.outputs) {
        if (o.kind === "splat" && isScene(selected.params)) continue; // all its moments at once
        if (o.kind !== "splat" && o.kind !== "motion" && o.kind !== "video" && o.kind !== "image") continue;
        let file = finishedFile(selected, m.name, o.key);
        const old = !file;
        if (!file) {
          // Made to stand still again: the movement from before is no longer its own.
          if ((m.switch || m.with) && selected.stages[m.name]?.skipped) continue;
          // Not made again yet: show what was there before the rerun.
          const before = selected.previous?.stages[m.name]?.outputs[o.key];
          if (!before?.startsWith(`${m.name}/`)) continue;
          file = `previous/${before}`;
        }
        let made = (old ? selected.previous : selected)?.stages[m.name]?.started ?? 0;
        let motion: string | undefined, sound: string | undefined;
        if (o.kind === "motion") {
          // A movement is shown on the splat it was made for: the one set aside with it, or else the one still in place.
          const before = old ? selected.previous?.stages.finish?.outputs.splat : undefined;
          const splat = before ? `previous/${before}` : finishedFile(selected, "finish", "splat");
          if (!splat) continue;
          [motion, file] = [file, splat];
          // What is said along with it.
          const said = old ? selected.previous?.stages.drive?.outputs.sound : finishedFile(selected, "drive", "sound");
          if (said) sound = old ? `previous/${said}` : said;
          made = Math.max(made, (before ? selected.previous : selected)?.stages.finish?.started ?? 0);
        }
        found.push({ key: `${m.name}.${o.key}`, label: `${o.label ?? o.key}${old ? " (before)" : ""}`, file, kind: o.kind === "motion" ? "splat" : o.kind, tip: o.description ?? "", old, made, motion, sound });
      }
    }
    // One that a stage made is among its pictures already.
    const photo = photoOf(selected);
    if (photo && !/^(concept|cutout|place)\//.test(photo)) found.push({ key: "input.photo", label: "Photo", file: photo, kind: "image", tip: "", old: false, made: 0 });
    const rank = { splat: 0, video: 1, image: 2 };
    return found.sort((a, b) => rank[a.kind] - rank[b.kind]);
  });
  // By default the splat; while there is none yet, the newest picture made on the way. A driving video that waits for the user goes first.
  const waiting = $derived(selected?.stages.drive?.status === "review" ? "drive.video" : null);
  const shown = $derived(available.find((c) => c.key === pick) ?? available.find((c) => c.key === waiting) ?? available[0] ?? null);
  const shownUrl = $derived(selected && shown ? fileUrl(selected.id, shown.file) : null);
  // A film with sound waits for the user to start it.
  const talks = $derived(shown?.key === "render.video" && !!selected && !!finishedFile(selected, "drive", "sound"));
  // The same address is another file after a rerun.
  const version = $derived(`?v=${shown?.made ?? 0}`);

  const idle = $derived(!!selected && !["queued", "running", "review"].includes(selected.status));
  const canChange = $derived(idle && shown?.key === "finish.splat" && !shown.old);
  const canFilm = $derived(canChange || (idle && !!shown?.motion && !shown.old));

  // Making a finished splat move. The chosen video stands beside the still splat, to compare the pose.
  const drive = $derived(stages.find((m) => m.name === "drive" && (!m.kinds?.length || m.kinds.includes(selected?.kind ?? ""))));
  const mayMove = $derived((idle || !!waiting) && !!selected && !!finishedFile(selected, "finish", "splat"));
  let pose = $state.raw<{ src: File | string; at: number } | null>(null);
  let poseLength = $state(0);
  const posing = $derived(!!pose);
  $effect(() => {
    if (posing) pick = "finish.splat";
  });

  async function readAbout(job: string, file: string): Promise<About | null> {
    const answer = await fetch(fileUrl(job, file.replace(/splat\.ply$/, "splat.json")), { cache: "no-store" });
    return answer.ok ? answer.json() : null;
  }
  // The splat on screen with its description, loaded together so that they always belong to each other.
  let onScreen = $state.raw<{ url: string; about: About | null; motion: string | null; sound: string | null; points: string | null } | null>(null);
  // A place comes as coloured points too.
  const pointsOf = (job: Job) => {
    if (shown?.key !== "finish.splat") return "";
    const file = shown.old ? job.previous?.stages.finish?.outputs.points : finishedFile(job, "finish", "points");
    return file ? fileUrl(job.id, shown.old ? `previous/${file}` : file) + version : "";
  };
  // A text, so that news about a job that changes nothing here does not load it again.
  const wanted = $derived(selected && shown?.kind === "splat" ? JSON.stringify([selected.id, shown.file, shownUrl + version, shown.motion ? fileUrl(selected.id, shown.motion) + version : "", shown.sound ? fileUrl(selected.id, shown.sound) + version : "", pointsOf(selected)]) : "");
  $effect(() => {
    if (!wanted) return void (onScreen = null);
    const [job, file, full, motion, sound, points]: string[] = JSON.parse(wanted);
    let stopped = false;
    readAbout(job, file).catch(() => null).then((about) => {
      if (!stopped) onScreen = { url: full, about, motion: motion || null, sound: sound || null, points: points || null };
    });
    return () => (stopped = true);
  });

  // Another splat beside this one: the version before the last rerun, or that of another job.
  let compareWith = $state("");
  let beside = $state.raw<{ url: string; about: About | null } | null>(null);
  const others = $derived.by(() => {
    const list: { key: string; label: string; job: string; file: string; made: number }[] = [];
    const before = selected?.previous?.stages.finish?.outputs.splat;
    if (selected && before?.startsWith("finish/") && shown && !shown.old) list.push({ key: "before", label: "Version before", job: selected.id, file: `previous/${before}`, made: selected.previous?.stages.finish?.started ?? 0 });
    for (const j of jobs) {
      const file = finishedFile(j, "finish", "splat");
      if (j.id !== selected?.id && file && !isScene(j.params)) list.push({ key: j.id, label: j.name, job: j.id, file, made: j.stages.finish?.started ?? 0 });
    }
    return list;
  });
  const other = $derived(JSON.stringify(others.find((o) => o.key === compareWith) ?? null));
  $effect(() => {
    const from: (typeof others)[number] | null = JSON.parse(other);
    if (!from) return void (beside = null);
    let stopped = false;
    readAbout(from.job, from.file).catch(() => null).then((about) => {
      if (!stopped) beside = { url: `${fileUrl(from.job, from.file)}?v=${from.made}`, about };
    });
    return () => (stopped = true);
  });

  /** Run one step of the selected job again with some settings changed; files stay as the server has them. */
  async function again(stage: string, changes: Record<string, unknown>, whole = false) {
    if (!selected) return;
    problem = "";
    const files = stages.find((m) => m.name === stage)?.settings.filter((s) => s.type === "path").map((s) => s.key) ?? [];
    const kept = Object.fromEntries(Object.entries(selected.params[stage] ?? {}).filter(([key]) => !files.includes(key)));
    try {
      upsert(await rerunJob(selected.id, stage, { [stage]: whole ? changes : { ...kept, ...changes } }));
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    }
  }

  // The two quick steps after the splat can be changed and run right under it.
  const LATER = ["render", "export"];
  let later = $state<Params>({});
  // What each form was filled with: it is filled again for another job, and when the job's own settings changed.
  const laterFrom: Record<string, string> = {};
  $effect(() => {
    if (!selected) return;
    for (const name of LATER) {
      const own = JSON.stringify([selected.id, selected.params[name] ?? {}]);
      if (laterFrom[name] === own) continue;
      laterFrom[name] = own;
      untrack(() => (later = { ...later, [name]: JSON.parse(own)[1] }));
    }
  });
  const laterStages = $derived(stages.flatMap((m) => (LATER.includes(m.name) && selected?.stages[m.name] ? [fitting(m, selected.params)] : [])));

  // Cuts that leave nothing stop the job before there is a splat to undo them on.
  const badCuts = $derived(idle && selected?.stages.finish?.status === "failed" ? readList<Edit>(selected.params.finish?.edits) : []);
  const setCuts = (edits: Edit[]) => again("finish", { edits: edits.length ? JSON.stringify(edits) : "" });

  async function refreshDisk() {
    try {
      disk = await getDisk();
    } catch {
      disk = null;
    }
  }

  async function freeSpace() {
    confirmSlim = false;
    try {
      await slimAll();
      await refresh();
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    }
    refreshDisk();
  }
  const bulky = $derived([...new Set(jobs.flatMap((j) => bulkyOf(j, stages)))]);
  const downloads = $derived.by(() => {
    if (!selected) return [];
    return stages.flatMap((m) =>
      m.outputs.flatMap((o) => {
        const file = finishedFile(selected, m.name, o.key);
        if (!file || o.kind === "data" || o.kind === "motion" || (o.kind === "image" && m.name !== "render") || m.name === "splat" || (o.key === "splat" && isScene(selected.params))) return [];
        return [{ label: o.label ?? o.key, tip: o.description ?? "", url: fileUrl(selected.id, file, true), key: `${m.name}.${o.key}` }];
      }),
    );
  });

  function upsert(job: Job) {
    const index = jobs.findIndex((j) => j.id === job.id);
    if (index < 0) jobs = [job, ...jobs];
    else jobs[index] = job;
  }

  async function refresh() {
    try {
      jobs = await getJobs();
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    }
  }

  // The window in which models are chosen. It opens by itself until that was done once.
  let modelList = $state.raw<ModelList | null>(null);
  let choosing = $state(false);
  let download = $state.raw<Download | null>(null);

  async function readModels() {
    try {
      modelList = await getModels();
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    }
  }
  async function openModels() {
    await readModels();
    choosing = modelList !== null;
  }
  setContext("models", openModels);

  /** After a choice, or when a model has arrived: what can be used has changed. */
  function modelsChanged() {
    getStages().then((s) => (stages = s), () => {});
    readModels();
  }
  async function followDownload() {
    try {
      const before = download;
      download = await getDownload();
      if (before?.running && (!download.running || download.done !== before.done)) modelsChanged();
    } catch {
      // The line at the top of the page says that the server is gone.
    }
  }
  $effect(() => {
    if (!download?.running) return;
    const timer = setInterval(followDownload, 1000);
    return () => clearInterval(timer);
  });

  onMount(() => {
    getStages().then((s) => (stages = s), (e) => (problem = e.message));
    readModels().then(() => (choosing = modelList?.answered === false));
    followDownload();
    getPresets().then((p) => (presets = p), () => {});
    refreshDisk();
    refresh();
    const stop = listen(upsert, (id) => (jobs = jobs.filter((j) => j.id !== id)), refresh, (why) => (lost = why));
    const tick = setInterval(() => (now = Date.now()), 1000);
    return () => {
      stop();
      clearInterval(tick);
    };
  });

  function addPhotos(files: Iterable<File>) {
    const good = [...files].filter(isImage);
    if (!good.length) {
      problem = "Only PNG, JPEG and WebP photos can be used.";
      return;
    }
    problem = "";
    if (!photos.length) photoSize = "";
    photos = [...photos, ...good];
  }

  function takeVideo(file: File | undefined) {
    if (!file) return;
    if (!/\.(mp4|mov|webm|gif)$/i.test(file.name)) {
      problem = "Only MP4, MOV, WebM and GIF videos can be used.";
      return;
    }
    problem = "";
    videoFile = file;
  }

  async function start() {
    if (source !== "photos") return startOne();
    sending = true;
    problem = "";
    const batch = photos;
    try {
      if (asPlace) {
        // Cameras number their files in the order in which they were taken.
        const place = [...batch].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
        const job = await createJob({ place, name: "Place", params: asked });
        upsert(job);
        selectedId = job.id;
        pick = null;
        photos = [];
        return;
      }
      if (asPerson || asHead || asSides) {
        const [image, ...views] = batch;
        const job = await createJob({ image, views, name: image.name.replace(/\.[^.]+$/, "").slice(0, 80) || "Untitled", params: laidOver(asked, given), review });
        upsert(job);
        selectedId = job.id;
        pick = null;
        photos = photos.filter((p) => !batch.includes(p));
        return;
      }
      for (const image of batch) {
        const job = await createJob({
          image,
          name: image.name.replace(/\.[^.]+$/, "").slice(0, 80) || "Untitled",
          params: asked,
          review,
        });
        upsert(job);
        // Show the first new job straight away, with whatever it has so far.
        if (image === batch[0]) {
          selectedId = job.id;
          pick = null;
        }
        photos = photos.filter((p) => p !== image);
      }
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    } finally {
      sending = false;
    }
  }

  async function startOne() {
    sending = true;
    problem = "";
    try {
      // The server names the job after the description.
      const job =
        source === "splat" && splatFile
          ? await createJob({ splat: splatFile, name: splatFile.name.replace(/\.[^.]+$/, "").slice(0, 80) || "Untitled", params: asked })
          : source === "video" && videoFile
            ? await createJob({ ...(asPlace || asFilmed ? { walk: videoFile } : { video: videoFile }), name: videoFile.name.replace(/\.[^.]+$/, "").slice(0, 80) || "Untitled", params: asHead ? laidOver(asked, { drive: { ...way.drive, ...params.drive } }) : asked, review: review && !asPlace && !asFilmed })
            : await createJob({ prompt: prompt.trim(), name: "", params: asked, review });
      upsert(job);
      selectedId = job.id;
      pick = null;
      if (source === "splat") splatFile = null;
      else if (source === "video") videoFile = null;
      else prompt = "";
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    } finally {
      sending = false;
    }
  }

  $effect(() => {
    // Follow the newest job until the user picks one.
    if (!selectedId && jobs.length) selectedId = jobs[0].id;
    if (selectedId && !jobs.some((j) => j.id === selectedId)) selectedId = jobs[0]?.id ?? null;
  });

  // So that the browser's tab says how things stand while the user does something else.
  const working = $derived(jobs.find((j) => j.status === "running"));
  const asking = $derived(jobs.some((j) => j.status === "review"));
  let finished = $state("");
  let wasWorking: string | null = null;
  $effect(() => {
    if (working) {
      wasWorking = working.id;
      finished = "";
    } else if (wasWorking) {
      const job = jobs.find((j) => j.id === wasWorking);
      wasWorking = null;
      finished = job?.status === "done" ? "Done" : job?.status === "failed" ? "Failed" : "";
    }
  });
  $effect(() => {
    const own = stages.filter((m) => working?.stages[m.name] && runs(m, working.params));
    const step = own.findIndex((m) => working?.stages[m.name].status === "running") + 1;
    const state = lost ? "No connection" : asking ? "Waiting for you" : working ? `Step ${step || 1} of ${own.length}` : finished;
    document.title = state ? `${state} · Selenarie` : "Selenarie";
  });

  // Disk use changes when a job stops working; look again then.
  let busy = 0;
  $effect(() => {
    const count = jobs.filter((j) => j.status === "queued" || j.status === "running").length;
    if (count < busy) refreshDisk();
    busy = count;
  });
</script>

{#if lost}<p class="lost" role="alert">{lost}</p>{/if}

{#if choosing && modelList}
  <Models
    list={modelList}
    {download}
    onlist={(l) => {
      modelList = l;
      modelsChanged();
    }}
    onsaved={(d) => {
      download = d;
      modelsChanged();
    }}
    onclose={() => (choosing = false)}
  />
{/if}

<div class="layout">
  <section class="left">
    <h1><img src={logo} alt="" />Selenarie <button type="button" class="models" onclick={openModels}>Models</button></h1>
    {#if download?.running}
      <p class="tip" role="status">
        Setting up {download.title}{download.waiting ? ", after the running job" : download.fraction != null ? `, ${Math.round(download.fraction * 100)} % of this file` : ""}. {download.left} left.
      </p>
    {:else if download?.failed.length}
      <p class="problem">{download.failed.map((f) => f.title).join(", ")} could not be set up. <button type="button" class="link" onclick={openModels}>See why</button></p>
    {/if}

    {#if canDescribe}
      <div class="group source" role="group" aria-label="Start from">
        <button type="button" class:on={source === "photos"} onclick={() => (source = "photos")}>Photos</button>
        <button type="button" class:on={source === "text"} onclick={() => (source = "text")}>Words</button>
        {#if canMove}<button type="button" class:on={source === "video"} onclick={() => (source = "video")}>Video</button>{/if}
        <button type="button" class:on={source === "splat"} onclick={() => (source = "splat")}>Splat</button>
      </div>
    {/if}

    {#if ((canPeople || canHeads) && source !== "splat") || (canPlace && source === "video")}
      <div class="group source" role="group" aria-label="What it is">
        <button type="button" class:on={!asPerson && !asHead && !asPlace} aria-pressed={!asPerson && !asHead && !asPlace} title={source === "video" ? "Anything that moves" : "Any thing or animal"} onclick={() => chooseModel(null)}>Object</button>
        {#if canPeople}<button type="button" class:on={asPerson} aria-pressed={asPerson} onclick={() => chooseModel(PEOPLE)}>Person</button>{/if}
        {#if canHeads}<button type="button" class:on={asHead} aria-pressed={asHead} title="A head that can talk" onclick={() => chooseModel(HEADS)}>Head</button>{/if}
        {#if canPlace && source !== "text"}<button type="button" class:on={asPlace} aria-pressed={asPlace} onclick={() => choosePlace(true)}>Place</button>{/if}
      </div>
    {/if}

    {#if source === "text"}
      <label class="describe">
        <span>{asPerson ? "Describe the person" : asHead ? "Describe the head" : "Describe the object"}</span>
        <textarea
          bind:value={prompt}
          rows="4"
          maxlength="2000"
          placeholder={asHead ? "Portrait of an old sailor with a grey beard, facing the camera" : "A bronze knight with a round shield and a red cape"}
          onkeydown={(e) => {
            if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && ready && !sending) start();
          }}
        ></textarea>
      </label>
      <p class="tip">A picture is drawn from this first, and the splat is made from the picture. Say what it is, what it is made of and its colours. One object works best. Tick the check box below to see the picture before the splat is made.</p>
    {:else if source === "splat"}
      <label class="describe">
        <span>A splat you already have</span>
        <input
          type="file"
          accept=".ply,.spz,.sog,.splat,.ksplat"
          onchange={(e) => {
            splatFile = e.currentTarget.files?.[0] ?? splatFile;
            // So that the same file can be chosen again; the line below says which one it is.
            e.currentTarget.value = "";
          }}
        />
      </label>
      {#if splatFile}
        <p class="own"><span class="name" title={splatFile.name}>{splatFile.name}</span> <span class="meta">{formatBytes(splatFile.size)}</span> <button type="button" class="link" onclick={() => (splatFile = null)}>Remove</button></p>
      {/if}
      <p class="tip">PLY, SPZ, SOG, SPLAT or KSPLAT, up to 1 GB. Clean it, cut parts away, film it and turn it into other file types. No model is needed.</p>
    {:else if source === "video"}
      <label
        class="drop"
        class:dragging
        ondragover={(e) => {
          e.preventDefault();
          dragging = true;
        }}
        ondragleave={() => (dragging = false)}
        ondrop={(e) => {
          e.preventDefault();
          dragging = false;
          takeVideo(e.dataTransfer?.files[0]);
        }}
      >
        <input
          type="file"
          accept=".mp4,.mov,.webm,.gif"
          onchange={(e) => {
            takeVideo(e.currentTarget.files?.[0]);
            e.currentTarget.value = "";
          }}
        />
        <strong>Drop a video here</strong>
        <span>or click to choose. MP4, MOV, WebM or GIF, up to 1 GB.</span>
      </label>
      {#if asPlace}
        <div class="group source" role="group" aria-label="From the video">
          <button type="button" class:on={!asScene} aria-pressed={!asScene} onclick={() => chooseScene(false)}>The place, still</button>
          <button type="button" class:on={asScene} aria-pressed={asScene} onclick={() => chooseScene(true)}>The moment, moving</button>
        </div>
      {/if}
      {#if asPerson && canPlace}
        <div class="group source" role="group" aria-label="How the person is made">
          <button type="button" class:on={!asFilmed} aria-pressed={!asFilmed} onclick={() => chooseFilmed(false)}>A figure that moves</button>
          <button type="button" class:on={asFilmed} aria-pressed={asFilmed} onclick={() => chooseFilmed(true)}>Just as filmed</button>
        </div>
      {/if}
      {#if asFilmed}<p class="tip">Five seconds of a person, to look at from all sides, with clothes and hair as they really moved. It takes about 45 minutes; sides the video does not show are made up. One person, from head to foot and large in the picture, with a camera that stands still. Choose where it begins under Settings. The person cannot be given other movements afterwards.</p>
      {:else if asScene}<p class="tip">A few seconds of what happens, to look at from a little to the side: people walking, a dance, a pot on the boil. It uses 5 seconds from the start of the video; choose others under Settings. Best in one take, sharp, with what moves in full sight. What the camera never saw stays empty, so keep near where it was filmed.</p>
      {:else if asPlace}<p class="tip">Film in one take, without cuts. Walk slowly through the place with the camera level, and look at everything from more than one spot. Move sideways; do not only turn where you stand. One to three minutes are plenty.</p>
      {:else if asHead}<p class="tip">The head is made from the first frame, then it does what the face in the video does, and says what is said. One face, large in the picture, facing the camera at the start. For a better likeness make the head from photos, and choose the video afterwards under Make it move.</p>
      {:else if asPerson}<p class="tip">The person is made from the first frame, then moves as in the video. Show the whole body, facing the camera at the start. Clothes and hair go along stiffly. You can give the person other movements later. For a sharper likeness make the person from photos, and choose the video afterwards under Make it move.</p>
      {:else}<p class="tip">The splat is made from the first frame, then it moves as in the video. Best results: one whole object, in sight all the time, and a camera that stands still.</p>{/if}
      {#if videoFile}
        <figure class="chosen">
          <div class="frame checker"><Frame src={videoFile} at={Number((asScene || asFilmed ? params.place?.clip_start : params.cutout?.start) ?? 0)} /></div>
          <figcaption>
            <span class="name" title={videoFile.name}>{videoFile.name}</span>
            <span class="meta">{formatBytes(videoFile.size)}</span>
            <button type="button" class="link" onclick={() => (videoFile = null)}>Remove</button>
          </figcaption>
        </figure>
      {/if}
    {:else}
    <label
      class="drop"
      class:dragging
      ondragover={(e) => {
        e.preventDefault();
        dragging = true;
      }}
      ondragleave={() => (dragging = false)}
      ondrop={(e) => {
        e.preventDefault();
        dragging = false;
        if (e.dataTransfer) addPhotos(e.dataTransfer.files);
      }}
    >
      <input
        type="file"
        accept="image/png,image/jpeg,image/webp"
        multiple
        onchange={(e) => {
          addPhotos(e.currentTarget.files ?? []);
          e.currentTarget.value = "";
        }}
      />
      <strong>Drop photos here</strong>
      <span>or click to choose. {asPlace ? `One photo, or up to ${MOST_OF_PLACE} of the same place; 50 to 150 are best.` : asPerson || asHead ? `Up to ${MOST_PHOTOS} photos of the same person.` : canSides ? "One photo is enough; several can show one object from all sides." : "Each photo becomes one splat."}</span>
    </label>
    {#if asPlace}
      {#if photos.length === 1}
        <div class="group source" role="group" aria-label="From one photo">
          {#each ONE_PHOTO as [value, label] (value)}
            <button type="button" class:on={onePhoto === value} aria-pressed={onePhoto === value} onclick={() => (params = { ...params, place: { ...params.place, one_photo: value } })}>{label}</button>
          {/each}
        </div>
        <p class="tip">{onePhoto === "as it is" ? "You get what the photo shows, with its depth: good for a small camera move, with holes when you go further." : onePhoto === "all around" ? "Everything beside and behind the photo is made up to fit it, so that you can turn all the way round. Another seed makes up another place." : "The way ahead is made up as you walk into the photo. Another seed makes up another place."} To have a place as it really is, add more photos.</p>
      {:else}<p class="tip">Move through the place and take a photo every step or two, so that each shows at least half of what the one before shows. Move sideways; do not only turn where you stand. Keep the zoom and the light as they are, and let nothing move. Bare walls and mirrors are hard.</p>{/if}
      {#if photos.length > 1 && photos.length < FEWEST_TO_FIT}
        <p class="tip">{photos.length} photos are looked at all at once (ZipSplat), which is quick. What none of them shows stays blurred. From {FEWEST_TO_FIT} on you can also have the splats fitted.</p>
      {:else if photos.length >= FEWEST_TO_FIT && photos.length <= MOST_AT_ONCE}
        <div class="group source" role="group" aria-label="How the place is made">
          {#each [["fitted", "Fitted"], ["at once", "At once"]] as const as [value, label] (value)}
            <button type="button" class:on={atOnce === (value === "at once")} aria-pressed={atOnce === (value === "at once")} onclick={() => (params = { ...params, place: { ...params.place, method: value } })}>{label}</button>
          {/each}
        </div>
        <p class="tip">{atOnce ? "All photos are looked at together (ZipSplat), which is quick. A little softer, but it copes with few photos and bare walls." : "The sharpest when the photos overlap well. Indoors, with so few photos, many may be left out; At once uses all of them."}</p>
      {/if}
    {:else if asHead}
      <p class="tip">A head that can talk: when it is made, choose Make it move and give it words, a voice or a video of a face. One photo from the front is enough; a few more from both sides give a better likeness. The eyes, nose and mouth have to be in sight in every photo. Everything below the shoulders is left out.</p>
    {:else if asPerson}
      <p class="tip">One photo is enough. If you have more from other sides, in the same clothes, add them: real ones are better than drawn ones. The pose does not matter: the person is stood up straight. For people and human-like characters; animals turn out human.</p>
    {:else if asSides}
      <p class="tip">Walk around the object, or turn it, and take a photo from each side: four is good, up to {MOST_PHOTOS}. Keep it the same way up, whole in every photo, and in the same light. The first photo becomes the front.</p>
    {:else}
      <p class="tip">Best results: one whole object, sharp, in even light. Shadows and highlights in the photo stay on the splat, and the sides you cannot see are guessed.</p>
    {/if}

    {#if severalObjects}
      <div class="group source" role="group" aria-label="What the photos show">
        <button type="button" class:on={!together} aria-pressed={!together} onclick={() => (together = false)}>One splat per photo</button>
        <button type="button" class:on={together} aria-pressed={together} onclick={() => (together = true)}>One object, several sides</button>
      </div>
    {/if}
    {#if tooMany}<p class="problem">That is {photos.length} photos; {most} at most. Remove some.</p>{/if}

    {#if photos.length === 1}
      {@const photo = photos[0]}
      <figure class="chosen">
        <div class="frame checker">
          {#key photo}
            <img
              use:preview={photo}
              alt={photo.name}
              onload={(e) => {
                const img = e.currentTarget as HTMLImageElement;
                photoSize = `${img.naturalWidth} × ${img.naturalHeight}`;
              }}
            />
          {/key}
        </div>
        <figcaption>
          <span class="name" title={photo.name}>{photo.name}</span>
          <span class="meta">{photoSize ? `${photoSize} · ` : ""}{formatBytes(photo.size)}</span>
          <button type="button" class="link" onclick={() => { photos = []; photoSize = ""; }}>Remove</button>
        </figcaption>
      </figure>
    {:else if photos.length > 1}
      {#if photos.length > 12}<p class="tip">{photos.length} photos <button type="button" class="link" onclick={() => (photos = [])}>Remove all</button></p>{/if}
      <ul class="thumbs">
        {#each photos.slice(0, 12) as photo (photo)}
          <li title={photo.name}>
            <div class="frame checker"><img use:preview={photo} alt={photo.name} /></div>
            <span>{photo.name}</span>
            <button type="button" class="remove" aria-label={`Remove ${photo.name}`} onclick={() => (photos = photos.filter((p) => p !== photo))}>✕</button>
          </li>
        {/each}
      </ul>
    {/if}
    {/if}

    {#if mayDraw}
      <label class="check">
        <input type="checkbox" checked={drawing} onchange={(e) => drawSides(e.currentTarget.checked)} />
        <span>Draw the other sides first</span>
      </label>
      <p class="tip">Left, back and right are drawn from your one photo, and the splat is made from all four. Adds just under a minute. Untick it to let the splat model guess.</p>
    {/if}

    {#if pauseLabel}
      <label class="check">
        <input type="checkbox" bind:checked={review} />
        <span>{pauseLabel}</span>
      </label>
    {/if}

    {#if presets.length}
      <label class="preset">
        <span>Preset</span>
        <select
          bind:value={presetName}
          onchange={() => {
            // A preset replaces whatever was changed by hand; it can be adjusted afterwards.
            const model = asPerson ? PEOPLE : asHead ? HEADS : null;
            const filmed = asFilmed;
            const scene = asScene;
            params = structuredClone($state.snapshot(preset?.settings ?? {})) as Params;
            if (model) chooseModel(model);
            if (filmed) chooseFilmed(true);
            if (scene) chooseScene(true);
          }}
        >
          <option value="">Standard</option>
          {#each presets as p (p.name)}
            <option value={p.name}>{p.title}</option>
          {/each}
        </select>
      </label>
      {#if preset?.description}<p class="tip">{preset.description}</p>{/if}
    {/if}

    <Settings stages={settingStages} bind:values={params} {given} bind:cannot />

    <div class="go">
    {#if cannot}<p class="problem">{cannot} cannot run yet; the notice above says why.</p>{/if}
    <button type="button" class="primary start" disabled={!ready || sending || !!cannot} onclick={start}>
      {sending ? "Sending…" : source === "photos" && !asPerson && !asHead && !asSides && !asPlace && photos.length > 1 ? `Make ${photos.length} splats` : source === "splat" ? "Open splat" : asScene ? "Make moving scene" : asPlace ? "Make place" : source === "video" ? (asHead ? "Make talking head" : "Make moving splat") : "Make splat"}
    </button>
    {#if problem}<p class="problem" role="alert">{problem}</p>{/if}
    </div>
  </section>

  <section class="middle">
    <div class="toolbar">
      <div class="group" role="group" aria-label="Show">
        {#each available as c (c.key)}
          <button type="button" class:on={shown?.key === c.key} title={c.tip} onclick={() => (pick = c.key)}>{c.label}</button>
        {/each}
      </div>
      {#if shown?.kind === "splat"}
        <div class="group" role="group" aria-label="View tools">
          {#if others.length}
            <select bind:value={compareWith} aria-label="Compare with" title="Shows another splat beside this one">
              <option value="">Compare with…</option>
              {#each others as o (o.key)}<option value={o.key}>{o.label}</option>{/each}
            </select>
          {/if}
          <button type="button" title="Download this view as a picture" onclick={() => viewer?.snapshot(selected?.name ?? "splat")}>Save view</button>
        </div>
      {/if}
    </div>
    <div class="stage" class:pair={pose && shown?.key === "finish.splat"}>
      {#if shown?.kind === "splat"}
        {#if onScreen}
          <SplatViewer
            bind:this={viewer}
            job={selected?.id ?? ""}
            url={onScreen.url}
            about={onScreen.about}
            motion={onScreen.motion}
            sound={onScreen.sound}
            points={onScreen.points}
            compare={beside}
            edits={readList<Edit>(selected?.params.finish?.edits)}
            keys={readList<CameraKey>(selected?.params.render?.keys)}
            asPhoto={posing}
            onedits={canChange ? setCuts : undefined}
            onkeys={canFilm ? (keys, seconds) => {
              // As long as the movement, just as it was played here.
              const changes = { ...later.render, enabled: true, move: "by hand", keys: JSON.stringify(keys), ...(seconds ? { seconds } : {}) };
              later = { ...later, render: changes };
              pick = "render.video";
              again("render", changes, true);
            } : undefined}
          />
        {/if}
        {#if pose && shown.key === "finish.splat"}
          <figure class="pose">
            <div><Frame src={pose.src} at={pose.at} bind:length={poseLength} /></div>
            <figcaption>The video has to start in this pose</figcaption>
          </figure>
        {/if}
      {:else if shown?.kind === "video" && shownUrl}
        <!-- svelte-ignore a11y_media_has_caption -->
        <div class="picture checker">{#key shownUrl + version}<video src={shownUrl + version} controls loop autoplay={!talks} muted={!talks} playsinline></video>{/key}</div>
        {#if shown.file.endsWith(".mov")}<p class="tip over">ProRes is made for editing programs; most browsers cannot play it. Download it below.</p>{/if}
      {:else if shown && shownUrl}
        <div class="picture checker"><img src={shownUrl + version} alt={shown.label} /></div>
      {:else}
        <div class="picture"><p class="tip">{selected ? "The first result shows up here." : "Add a photo on the left to make your first splat."}</p></div>
      {/if}
    </div>
    {#if drive && mayMove && selected}
      {#key selected.id}
        <Move job={selected} {drive} motion={stages.find((m) => m.with?.startsWith("drive."))} bind:pose length={poseLength} onstarted={(job) => { upsert(job); if (selectedId === job.id) pick = null; }} />
      {/key}
    {/if}
    {#if badCuts.length}
      <p class="downloads">
        The last cut may be why this step failed.
        <button type="button" onclick={() => setCuts(badCuts.slice(0, -1))}>Take back the last cut</button>
        <button type="button" onclick={() => setCuts([])}>Take back all cuts</button>
      </p>
    {/if}
    {#if downloads.length}
      <p class="downloads">
        Download:
        {#each downloads as d (d.key)}<a href={d.url} title={d.tip}>{d.label}</a>{/each}
      </p>
    {/if}
    {#if idle && selected && laterStages.length && finishedFile(selected, "finish", "splat")}
      <div class="later">
        {#each laterStages as m (m.name)}
          <div>
            <Settings stages={[m]} bind:values={later} prefix="later-" />
            <button type="button" onclick={() => again(m.name, { ...later[m.name] }, true)}>{m.name === "render" ? "Film again" : "Write these files"}</button>
          </div>
        {/each}
      </div>
    {/if}
  </section>

  <section class="right">
    <h2>Jobs</h2>
    {#if disk && jobs.length}
      <p class="disk">
        <span>{formatBytes(disk.total)} used{disk.free != null ? ` · ${formatBytes(disk.free)} free` : ""}</span>
        {#if confirmSlim}
          <span class="ask">Delete the versions from before the last rerun of every finished job{bulky.length ? `, and large files that can be made again (${bulky.join(", ")})` : ""}? What you see now stays.</span>
          <button type="button" class="danger" onclick={freeSpace}>Free space</button>
          <button type="button" onclick={() => (confirmSlim = false)}>Keep</button>
        {:else}
          <button type="button" class="link" onclick={() => (confirmSlim = true)}>Free space</button>
        {/if}
      </p>
    {/if}
    {#if !jobs.length}
      <p class="tip">Nothing yet. Jobs run one at a time, in the order you add them.</p>
    {/if}
    {#each jobs as job (job.id)}
      <JobCard
        {job}
        {stages}
        {now}
        bytes={disk?.jobs[job.id]}
        selected={job.id === selectedId}
        onselect={() => { selectedId = job.id; pick = null; compareWith = ""; }}
        onchange={refreshDisk}
      />
    {/each}
  </section>
</div>

<style>
  .layout {
    display: grid;
    grid-template-columns: 22rem minmax(0, 1fr) 21rem;
    gap: 1rem;
    height: 100%;
    padding: 1rem;
  }
  section {
    min-height: 0;
    overflow-y: auto;
  }
  h1 {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin: 0 0 0.75rem;
    font-size: 1.25rem;
  }
  h1 .models {
    margin-left: auto;
    font-size: 0.86rem;
    font-weight: 500;
  }
  h1 img {
    width: 2rem;
    height: 2rem;
  }
  h2 {
    margin: 0 0 0.6rem;
    font-size: 1rem;
  }
  .drop {
    display: grid;
    gap: 0.2rem;
    place-items: center;
    padding: 1.6rem 1rem;
    border: 2px dashed var(--line);
    border-radius: var(--radius);
    text-align: center;
    color: var(--muted);
    cursor: pointer;
  }
  .drop strong {
    color: var(--text);
  }
  .drop.dragging,
  .drop:hover {
    border-color: var(--accent);
    background: var(--accent-soft);
  }
  .drop input {
    position: absolute;
    opacity: 0;
    width: 1px;
    height: 1px;
  }
  .drop:focus-within {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }
  .tip {
    margin: 0.5rem 0 0.75rem;
    font-size: 0.8rem;
    color: var(--muted);
  }
  .source {
    margin-bottom: 0.75rem;
  }
  .drop + .source {
    margin-top: 0.5rem;
  }
  .source button {
    flex: 1;
  }
  .describe {
    display: grid;
    gap: 0.35rem;
    font-size: 0.9rem;
    font-weight: 600;
  }
  .describe textarea {
    font: inherit;
    font-weight: normal;
    resize: vertical;
    min-height: 5rem;
    padding: 0.5rem 0.6rem;
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: var(--panel);
    color: var(--text);
  }
  .describe textarea:focus {
    outline: 2px solid var(--accent);
    outline-offset: 1px;
  }
  .checker {
    background: repeating-conic-gradient(#2b2e34 0% 25%, #1f2125 0% 50%) 0 0 / 16px 16px;
  }
  .frame {
    border-radius: var(--radius);
    overflow: hidden;
  }
  .frame img {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: contain;
  }
  .chosen {
    margin: 0 0 0.75rem;
  }
  .chosen .frame {
    height: 16rem;
    border: 1px solid var(--line);
  }
  .chosen figcaption {
    display: flex;
    align-items: baseline;
    gap: 0.5rem;
    margin-top: 0.35rem;
    font-size: 0.84rem;
  }
  .chosen .name {
    flex: 1;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .own {
    display: flex;
    gap: 0.5rem;
    margin: 0.5rem 0 0;
    font-size: 0.84rem;
  }
  .own .name {
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .own .meta,
  .chosen .meta {
    color: var(--muted);
    white-space: nowrap;
  }
  .thumbs {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.5rem;
    list-style: none;
    margin: 0 0 0.75rem;
    padding: 0;
    font-size: 0.75rem;
  }
  .thumbs li {
    position: relative;
    display: grid;
    gap: 0.2rem;
    min-width: 0;
  }
  .thumbs .frame {
    aspect-ratio: 1;
    border: 1px solid var(--line);
  }
  .thumbs span {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    color: var(--muted);
  }
  .thumbs .remove {
    position: absolute;
    top: 0.25rem;
    right: 0.25rem;
    padding: 0 0.35rem;
    line-height: 1.4;
    font-size: 0.75rem;
  }
  .disk {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem 0.6rem;
    margin: 0 0 0.6rem;
    font-size: 0.8rem;
    color: var(--muted);
  }
  .disk .ask {
    flex-basis: 100%;
    color: var(--text);
  }
  .picture.checker {
    background: repeating-conic-gradient(#2b2e34 0% 25%, #1f2125 0% 50%) 0 0 / 24px 24px;
  }
  .check {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin: 0.25rem 0 0.6rem;
    font-size: 0.9rem;
  }
  .preset {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin: 0.25rem 0 0.5rem;
    font-size: 0.9rem;
    font-weight: 600;
  }
  .preset select {
    flex: 1;
  }
  .lost {
    position: fixed;
    inset: 0 0 auto 0;
    z-index: 10;
    margin: 0;
    padding: 0.6rem 1rem;
    background: #7a2e26;
    color: #fff;
    text-align: center;
  }
  /* Always in sight, however long the settings above it are. */
  .go {
    position: sticky;
    bottom: 0;
    padding: 0.75rem 0 0.25rem;
    background: var(--bg);
  }
  .start {
    width: 100%;
    padding: 0.6rem;
  }
  .problem {
    margin: 0.6rem 0 0;
    color: #ff9c92;
    font-size: 0.86rem;
    overflow-wrap: anywhere;
  }
  .middle {
    display: flex;
    flex-direction: column;
    gap: 0.6rem;
  }
  /* What does not fit scrolls into view. Nothing gives way: squeezed parts would lie on top of each other. */
  .middle > :global(*) {
    flex: none;
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 0.5rem;
  }
  .group {
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem;
  }
  .group button.on {
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--accent);
  }
  .middle > .stage {
    flex: 1 0 320px;
  }
  .picture {
    display: grid;
    place-items: center;
    width: 100%;
    height: 100%;
    min-height: 320px;
    border-radius: var(--radius);
    background: #1b1d21;
    overflow: hidden;
  }
  .picture {
    position: relative;
  }
  .picture img,
  .picture video {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
  }
  .group select {
    width: auto;
    max-width: 14rem;
  }
  .stage {
    position: relative;
  }
  .stage.pair {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.6rem;
  }
  .pose {
    display: flex;
    flex-direction: column;
    min-height: 0;
    margin: 0;
    border-radius: var(--radius);
    background: #1b1d21;
    overflow: hidden;
  }
  .pose div {
    flex: 1;
    min-height: 0;
  }
  .pose figcaption {
    padding: 0.5rem;
    font-size: 0.84rem;
    text-align: center;
  }
  .tip.over {
    position: absolute;
    inset: auto 1rem 1rem;
    text-align: center;
  }
  .later {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.75rem;
  }
  .later button {
    margin-top: 0.4rem;
  }
  .downloads {
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem 1rem;
    margin: 0;
    font-size: 0.84rem;
    color: var(--muted);
  }
  .right :global(.card + .card) {
    margin-top: 0.6rem;
  }
  @media (max-width: 1100px) {
    .layout {
      grid-template-columns: minmax(0, 1fr);
      height: auto;
    }
    section {
      overflow: visible;
    }
    .middle > .stage {
      height: 60vh;
      flex: none;
    }
  }
</style>
