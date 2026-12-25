// Types and calls for the local server (app/server). Same origin; the session cookie authenticates.

export type Status = "pending" | "queued" | "running" | "done" | "review" | "failed" | "cancelled";

export interface Setting {
  key: string;
  type: "int" | "float" | "bool" | "path" | "string" | "colour";
  default?: unknown;
  min?: number;
  max?: number;
  choices?: (string | number)[];
  /** Choices that mean nothing without another setting of the stage. */
  needs?: Record<string, string>;
  label?: string;
  help?: string;
  /** Set by the page in its own way; not in the settings form. */
  hidden?: boolean;
}

export interface Manifest {
  name: string;
  title: string;
  description: string;
  order: number;
  settings: Setting[];
  /** The kinds of job it is part of; none named means all. */
  kinds?: string[];
  /** The setting that turns it on (`enabled` when none is named), or those of other stages it goes along with: `stage.setting`, joined by ` | `. */
  switch?: string;
  with?: string;
  outputs: Output[];
  /** `setting=value` choices that cannot be used on this computer (no model for them), and why. */
  unavailable?: Record<string, string>;
  /** Present when the stage can stop halfway for the user to check its result. */
  pause?: { setting?: string; label?: string; message?: string; accept?: string; retry?: string; when?: string };
}

/** A file a stage makes. `kind` says how the page treats it: splat, motion (of the finished splat), video and image are shown, data is not listed. */
export interface Output {
  key: string;
  file: string;
  label?: string;
  kind?: "splat" | "motion" | "video" | "image" | "sound" | "page" | "file" | "data";
  description?: string;
  /** Large, and made again by running the stage: Free space deletes it. */
  bulky?: boolean;
}

export interface StageState {
  status: Status;
  fraction?: number | null;
  message?: string | null;
  started?: number | null;
  seconds?: number | null;
  error?: string | null;
  outputs: Record<string, string>;
  /** The stage was switched off and did nothing. */
  skipped?: boolean;
  /** What the user should know about the result: a doubt, or why a stage that was switched on did nothing. */
  warnings?: string[];
  /** Kept from the version before, because nothing it depends on had changed. */
  reused?: boolean;
  /** The models that made the result, and what their licences allow. */
  models?: { id: string; title: string; terms: "open" | "conditions" | "noncommercial"; licence: string; url: string }[];
}

export interface Job {
  id: string;
  name: string;
  created: number;
  status: Status;
  /** What the job started from: "object" for a photo or a description, "import" for a splat of the user's own. */
  kind: string;
  review?: boolean;
  params: Record<string, Record<string, unknown>>;
  stages: Record<string, StageState>;
  /** What the job had made before its last rerun; those files lie under `previous/`. */
  previous?: { from: string; status: Status; stages: Record<string, StageState> };
  /** Why the last change to the job could not be written to the disk. */
  unsaved?: string;
  /** Why its turn has come and it does not begin yet. */
  held?: string;
}

/** A model Selenarie can use (stages/models.toml), and how things stand with it on this computer. */
export interface Model {
  id: string;
  title: string;
  use: string;
  /** The part of the pipeline it is for. */
  step: string;
  /** A job needs one model of each group. */
  group: string | null;
  size_gb: number;
  /** Disk space it takes while it is set up, where that is more. */
  peak_gb: number | null;
  licence: string;
  url: string;
  terms: "open" | "conditions" | "noncommercial";
  /** For a non-commercial model: what does the same job commercially. */
  instead: string | null;
  note: string | null;
  sets: string[];
  needs: string[];
  /** Empty when it only comes along with other models. */
  files: string[];
  installed: boolean;
  /** The program that sets it up has changed since. */
  outdated: boolean;
  using: boolean;
  /** Why it cannot run on this computer. */
  unfit: string | null;
  /** Its licence has to be accepted (non-commercial ones only), and when that was done (seconds since 1970). */
  asks: boolean;
  accepted: number | null;
  /** Programs still to be installed with it; models with the same folder share them. */
  programs: { folder: string; gb: number } | null;
}
export interface ModelList {
  /** False until models were chosen for the first time. */
  answered: boolean;
  models: Model[];
  /** Programs that every model needs are missing or have changed, and what they take. */
  programs_waiting: boolean;
  programs_gb: number;
  free_gb: number | null;
  /** What this computer is too small for. */
  computer: string[];
  /** The user's ComfyUI, whose models are used too. */
  comfyui: {
    place: string | null;
    /** Named by the user, not found by itself. */
    chosen: boolean;
    /** Named when Selenarie was started, so it cannot be changed here. */
    fixed: boolean;
    problem: string | null;
    /** The model files in it that Selenarie can use. */
    files: string[];
  };
}
export interface Download {
  running: boolean;
  title: string;
  model: string | null;
  fraction: number | null;
  line: string;
  waiting: boolean;
  done: number;
  left: number;
  failed: { title: string; why: string }[];
}

export type Params = Record<string, Record<string, unknown>>;

/** A named set of setting changes (stages/presets.toml). */
export interface Preset {
  name: string;
  title: string;
  description: string;
  settings: Params;
}

/** True when a stage has something to do in a job with these settings (as Manifest::is_on on the server). */
export function runs(m: Manifest, settings: Params): boolean {
  const on = (value: unknown) => value !== false && value !== "off";
  if (m.with)
    return m.with.split(" | ").some((one) => {
      const [stage, key] = one.split(".");
      return on(settings[stage]?.[key] ?? false);
    });
  const key = m.switch ?? "enabled";
  const own = m.settings.find((s) => s.key === key);
  return on(settings[m.name]?.[key] ?? (own ? own.default : true));
}

/** A scene that moves, made from a short video. Its splat holds all moments at once, and is only shown one by one. */
export const isScene = (settings: Params) => settings.place?.moving === true;
/** One person of a video instead of all that happens in it: seen from all sides, and always equally long. */
export const isFilmed = (settings: Params) => isScene(settings) && settings.place?.filmed === "person";

/** `over` laid over `settings`, stage by stage. */
export const laidOver = (settings: Params, over: Params): Params => ({
  ...settings,
  ...Object.fromEntries(Object.entries(over).map(([stage, own]) => [stage, { ...settings[stage], ...own }])),
});

/** True when a stage with these settings of its own has each value in `when`: `setting=value`, joined by ` + `. */
export const holds = (m: Manifest, when: string, own: Record<string, unknown> = {}) =>
  when.split(" + ").every((one) => {
    const [key, value] = one.split("=");
    return String(own[key] ?? m.settings.find((s) => s.key === key)?.default) === value;
  });

/** Why the setting `s` cannot have this value beside the others in `own`: its model was not chosen or downloaded. */
export const blocked = (m: Manifest, s: Setting, value: unknown, own: Record<string, unknown> = {}) =>
  Object.entries(m.unavailable ?? {}).find(([when]) => when.split(" + ").includes(`${s.key}=${value}`) && holds(m, when, { ...own, [s.key]: value }))?.[1];

/** True when a job with these settings can stop after the stage for the user to look at its result. */
export const stops = (m: Manifest, settings: Params) => !!m.pause && (!m.pause.when || holds(m, m.pause.when, settings[m.name]));

const isVideo = (file: unknown): file is string => typeof file === "string" && /\.(mp4|mov|webm|gif)$/i.test(file);

/** The photo a job was made from. For a job from a video it is the first frame, once the cut-out has taken it. */
export function photoOf(job: Job): string | null {
  if (job.kind === "place") return job.stages.place?.outputs.first ?? null;
  const image = job.params.cutout?.image ?? job.params.splat?.image;
  if (isVideo(image)) return job.stages.cutout?.outputs.photo ?? null;
  return typeof image === "string" ? image : null;
}

/** The driving video is one of the user's own, and maybe the same that the splat was made from. */
export const ownVideo = (settings: Params) => settings.drive?.source === "video";
export const sameVideo = (settings: Params) => ownVideo(settings) && !!settings.drive?.video && settings.drive.video === settings.cutout?.image;

/** The splat models for people, for heads that talk and for one object in several photos, and how many photos these take. */
export const PEOPLE = "lhmpp";
export const HEADS = "uika";
export const SIDES = "reconviagen";
/** For one real thing in a photo; it has none of the settings of Idol. */
export const THINGS = "sam3d";
export const MOST_PHOTOS = 8;
/** From how many photos on splats can be fitted to them, how many are looked at together when a place is made at once, and the most there can be. */
export const FEWEST_TO_FIT = 8;
export const MOST_AT_ONCE = 48;
export const MOST_OF_PLACE = 200;

/** A stage for the form: what the page sets in its own way, or what does nothing in such a job, is not shown. */
export function fitting(m: Manifest, settings: Params): Manifest {
  let out: string[] = [];
  if (m.name === "cutout" && !isVideo(settings.cutout?.image)) out = ["start"];
  if (m.name === "splat") {
    const model = settings.splat?.model;
    const own = ["gaussians", "framing", "sharper_face", "steps", "guidance", "photo_colours"];
    out = model === PEOPLE ? [...own, "seed"] : model === HEADS ? [...own, "stance", "seed"] : model === SIDES ? [...own, "stance"] : model === THINGS ? [...own.slice(0, -1), "stance"] : ["stance", "photo_colours"];
  }
  const scene = isScene(settings);
  if (m.name === "place" && !scene && settings.place?.from !== "one" && settings.place?.method === "at once") out = m.settings.map((s) => s.key).filter((key) => key !== "method" || !settings.place?.walk);
  else if (m.name === "place") out = scene ? ["from", "moving", "filmed", "one_photo", "frames", "check", "method", ...(isFilmed(settings) ? ["clip_seconds", "clip_fps", "most_splats"] : [])] : ["from", "moving", "filmed", "clip_start", "clip_seconds", "clip_fps", ...(settings.place?.from === "one" ? ["method", "quality", "most_splats", "frames", "check", ...((settings.place.one_photo ?? "as it is") === "as it is" ? ["seed"] : [])] : ["one_photo", ...(settings.place?.walk ? [] : ["frames", "method"])])];
  if (m.name === "finish" && (settings.place?.photos || settings.place?.walk)) out = ["clean"]; // nothing is cut out of a place
  const bones = settings.drive?.follow === "skeleton";
  const talks = settings.drive?.follow === "face";
  const by = settings.drive?.source;
  if (m.name === "drive") {
    out = ["source", "words", "start", ...(settings.splat?.model === PEOPLE ? [] : ["follow"]), ...(talks && by === "words" ? [] : ["speaker"])];
    if (talks) out.push("model", "camera", "fps", "cutter", "timeout_minutes", by === "video" ? "seed" : "seconds");
    else if (bones) out.push("model", "fps", "cutter", "timeout_minutes", ownVideo(settings) ? "seed" : "camera");
    else out.push("camera", ...(ownVideo(settings) ? ["model", "seed", "timeout_minutes"] : ["fps"]));
  }
  if (m.name === "motion") out = talks || scene ? m.settings.map((s) => s.key) : bones ? m.settings.map((s) => s.key).filter((key) => key !== "place") : ["follow", "place"];
  if ((settings.drive?.source ?? "off") === "off" && !scene) {
    if (m.name === "render") out = ["version", "again"];
    if (m.name === "export") out = ["moving_page", "sequence"];
  }
  return out.length ? { ...m, settings: m.settings.map((s) => (out.includes(s.key) ? { ...s, hidden: true } : s)) } : m;
}

/** The large files of a job that Free space deletes along with the version before. */
export const bulkyOf = (job: Job, stages: Manifest[]) =>
  stages.flatMap((m) => m.outputs.filter((o) => o.bulky && job.stages[m.name]?.outputs[o.key]).map((o) => o.label ?? o.key));

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    throw new Error((await response.text()) || `Request failed (${response.status})`);
  }
  return (response.status === 204 ? undefined : await response.json()) as T;
}

// The latest news of every job. The answer to a request can arrive after news that is newer than it.
const latest = new Map<string, Job>();
async function changed(id: string, path: string, init: RequestInit): Promise<Job> {
  const before = latest.get(id);
  const job = await call<Job>(path, init);
  const now = latest.get(id);
  return now && now !== before ? now : job;
}

export const getStages = () => call<Manifest[]>("/api/stages");
export const getPresets = () => call<Preset[]>("/api/presets");
export const getJobs = () => call<Job[]>("/api/jobs");
export const cancelJob = (id: string) => call<void>(`/api/jobs/${id}/cancel`, { method: "POST" });
const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "content-type": "application/json" },
  body: JSON.stringify(body),
});

export const getModels = () => call<ModelList>("/api/models");
/** Use these models from now on, and fetch what is missing. `accept`: non-commercial ones whose licence was accepted just now. */
export const chooseModels = (using: string[], accept: string[]) => call<Download>("/api/models", json("POST", { using, accept }));
/** Look for model files in this ComfyUI too; with an empty name, in one that is in a usual place. */
export const chooseFolder = (folder: string) => call<ModelList>("/api/models/folder", json("POST", { folder }));
export const getDownload = () => call<Download>("/api/models/progress");
export const stopDownload = () => call<void>("/api/models/stop", { method: "POST" });

/** Go on after a check; `params` carries settings changed while checking. */
export const continueJob = (id: string, params?: Params) => changed(id, `/api/jobs/${id}/continue`, json("POST", { params }));
/** Exchange the job's results with the version from before its last rerun. */
export const swapPrevious = (id: string) => changed(id, `/api/jobs/${id}/previous`, { method: "POST" });
export const renameJob = (id: string, name: string) => call<Job>(`/api/jobs/${id}`, json("PATCH", { name }));
/** Delete a finished job's bulky intermediate files. */
export const slimJob = (id: string) => call<{ freed: number }>(`/api/jobs/${id}/slim`, { method: "POST" });
export const slimAll = () => call<{ freed: number }>("/api/slim", { method: "POST" });

export interface Disk {
  jobs: Record<string, number>;
  total: number;
  free: number | null;
}
export const getDisk = () => call<Disk>("/api/disk");

export function formatBytes(bytes: number): string {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1e6))} MB`;
}

export const deleteJob = (id: string) => call<void>(`/api/jobs/${id}`, { method: "DELETE" });

export const rerunJob = (id: string, from: string, params?: Params) =>
  changed(id, `/api/jobs/${id}/run`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ from, params }),
  });

/** Keep a video or a recording for a finished job. Gives its path, for the setting of that name in a rerun from the drive stage. */
export async function addFile(id: string, what: "video" | "voice", file: File): Promise<string> {
  const form = new FormData();
  form.append(what, file);
  return (await call<{ path: string }>(`/api/jobs/${id}/video`, { method: "POST", body: form })).path;
}

/** A job from a photo, a video whose first frame is the photo, a splat file, or a description (`prompt`) that is drawn into a picture first. */
export function createJob(input: {
  image?: File | null;
  /** More photos of the same person. */
  views?: File[];
  splat?: File | null;
  video?: File | null;
  /** Photos of a place, or a video of walking through it. */
  place?: File[];
  walk?: File | null;
  prompt?: string;
  name: string;
  params: Params;
  review?: boolean;
}) {
  const form = new FormData();
  // Settings go first so a bad value is refused before the files are stored.
  form.append("params", JSON.stringify(input.params));
  form.append("name", input.name);
  if (input.review) form.append("review", "1");
  if (input.image) form.append("image", input.image);
  for (const view of input.views ?? []) form.append("view", view);
  for (const photo of input.place ?? []) form.append("photo", photo);
  if (input.walk) form.append("walk", input.walk);
  if (input.prompt) form.append("prompt", input.prompt);
  if (input.splat) form.append("splat", input.splat);
  if (input.video) form.append("video", input.video);
  return call<Job>("/api/jobs", { method: "POST", body: form });
}

export function fileUrl(job: string, relative: string, download = false): string {
  const path = relative.split("/").map(encodeURIComponent).join("/");
  return `/api/jobs/${job}/files/${path}${download ? "?download=1" : ""}`;
}

/** Live job updates. Returns a function that stops listening. `onLost` gets what to tell the user while there are none, and "" when they are back. */
export function listen(onJob: (job: Job) => void, onDeleted: (id: string) => void, onReconnect: () => void, onLost: (why: string) => void): () => void {
  const source = new EventSource("/api/events");
  let opened = false;
  source.addEventListener("open", () => {
    if (opened) onReconnect();
    opened = true;
    onLost("");
  });
  source.addEventListener("error", () => {
    // The browser tries again by itself, unless the server refused: after a restart the key in this page is an old one.
    onLost(
      source.readyState === EventSource.CLOSED
        ? "Selenarie was restarted. Open the new link from its terminal; this page no longer gets any news."
        : "No connection to Selenarie. What you see here may be out of date. Is it still running in its terminal?",
    );
  });
  source.addEventListener("job", (event) => {
    const data = JSON.parse((event as MessageEvent<string>).data);
    if (typeof data.deleted === "string") {
      latest.delete(data.deleted);
      return onDeleted(data.deleted);
    }
    latest.set(data.id, data as Job);
    onJob(data as Job);
  });
  return () => source.close();
}

export function formatSeconds(total: number): string {
  const s = Math.max(0, Math.round(total));
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
}
