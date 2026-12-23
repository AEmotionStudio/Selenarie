<script lang="ts">
  import { getContext, onDestroy, tick } from "svelte";
  import Settings from "./Settings.svelte";
  import { addVideo, fileUrl, fitting, ownVideo, rerunJob, runs, sameVideo, type Job, type Manifest, type Params } from "./api";

  // Makes the splat of a finished job move, or stand still again. Only the steps after the splat run.
  let {
    job,
    drive,
    motion,
    pose = $bindable(null),
    length,
    onstarted,
  }: {
    job: Job;
    drive: Manifest;
    motion?: Manifest;
    /** The moment of the chosen video that has to match the splat, for the page to show beside it. */
    pose?: { src: File | string; at: number } | null;
    /** How long that video is; 0 while that is not known. */
    length: number;
    onstarted: (job: Job) => void;
  } = $props();

  const openModels = getContext<() => void>("models");
  const moving = $derived(runs(drive, job.params));

  let open = $state(false);
  let panel = $state<HTMLElement | null>(null);
  let mode = $state<"words" | "video">("words");
  let words = $state("");
  let file = $state<File | null>(null);
  let start = $state(0);
  let values = $state<Params>({});
  let cannot = $state("");
  let sending = $state(false);
  let problem = $state("");
  // Sent already, so that trying again after a refusal does not send it twice.
  let sent: { file: File; path: string } | null = null;

  const before = $derived(typeof job.params.drive?.video === "string" ? job.params.drive.video : null);
  const given = $derived<Params>({ drive: { source: mode, video: file ? null : before }, cutout: { image: job.params.cutout?.image } });
  const same = $derived(sameVideo(given));
  const at = $derived(same ? Number(job.params.cutout?.start ?? 0) : start);
  const src = $derived(file ?? (before ? fileUrl(job.id, before) : null));
  const own = $derived([drive, motion].flatMap((m) => (m ? [fitting(m, given)] : [])));
  const ready = $derived(mode === "words" ? words.trim().length > 0 : !!src);

  $effect(() => {
    pose = open && mode === "video" && src ? { src, at } : null;
  });
  onDestroy(() => (pose = null));

  /** The job's settings of a stage. Files stay on the server, which keeps them by itself. */
  const kept = (m: Manifest) => Object.fromEntries(Object.entries(job.params[m.name] ?? {}).filter(([key]) => m.settings.find((s) => s.key === key)?.type !== "path"));

  function show() {
    mode = ownVideo(job.params) ? "video" : "words";
    words = String(job.params.drive?.words ?? "");
    start = Number(job.params.drive?.start ?? 0);
    file = null;
    values = $state.snapshot(Object.fromEntries([drive, motion].flatMap((m) => (m ? [[m.name, kept(m)]] : [])))) as Params;
    problem = "";
    open = true;
    tick().then(() => panel?.scrollIntoView({ block: "nearest" }));
  }

  async function run(changes: () => Promise<Params>) {
    sending = true;
    problem = "";
    try {
      const { id } = job;
      const next = await rerunJob(id, "drive", await changes());
      open = false;
      onstarted(next);
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    } finally {
      sending = false;
    }
  }
  function go() {
    if (cannot) return openModels();
    return run(async () => {
      if (mode === "words") return { ...values, drive: { ...values.drive, source: "words", words: words.trim() } };
      if (file && sent?.file !== file) sent = { file, path: await addVideo(job.id, file) };
      return { ...values, drive: { ...values.drive, source: "video", start, ...(file && sent ? { video: sent.path } : {}) } };
    });
  }
  const stop = () => run(async () => ({ drive: { ...kept(drive), source: "off" } }));
</script>

<div class="move">
  {#if !open}
    <div class="row">
      <button type="button" class:primary={!moving} onclick={show}>{moving ? "Change the movement" : "Make it move"}</button>
      {#if moving}<button type="button" disabled={sending} title="The splat stays as it is; the video and the files are made again without the movement." onclick={stop}>Back to a still splat</button>{/if}
    </div>
  {:else}
    <div class="panel" bind:this={panel}>
      <div class="row" role="group" aria-label="How it should move">
        <button type="button" class:on={mode === "words"} aria-pressed={mode === "words"} onclick={() => (mode = "words")}>Say it in words</button>
        <button type="button" class:on={mode === "video"} aria-pressed={mode === "video"} onclick={() => (mode = "video")}>Follow a video</button>
      </div>
      {#if mode === "words"}
        <textarea
          bind:value={words}
          rows="2"
          maxlength="1000"
          aria-label="What it does"
          placeholder="It walks slowly forward, swinging its arms"
          onkeydown={(e) => {
            if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && ready && !sending) go();
          }}
        ></textarea>
        <p>One movement, in one sentence. A video is made of it first, and the splat follows that.</p>
      {:else}
        <div class="row">
          <label class="file">
            <input
              type="file"
              accept=".mp4,.mov,.webm,.gif"
              onchange={(e) => {
                const next = e.currentTarget.files?.[0];
                if (next) [file, start] = [next, 0];
                e.currentTarget.value = "";
              }}
            />
            {src ? "Choose another video" : "Choose a video"}
          </label>
          {#if file}<span class="name" title={file.name}>{file.name}</span>{:else if before}<span>The video of this job</span>{/if}
        </div>
        {#if src && same}
          <p>The splat was made from this video, so the movement starts at that moment.</p>
        {:else if src && length}
          <label class="start">
            <span>Start at {start.toFixed(1)} s</span>
            <input type="range" min="0" max={Math.max(0, Math.floor(length * 10) / 10)} step="0.1" bind:value={start} />
          </label>
        {/if}
        {#if !src}<p>MP4, MOV, WebM or GIF, up to 1 GB. The video has to start in the pose of the splat, seen from the same side.</p>{/if}
      {/if}
      <Settings stages={own} bind:values {given} bind:cannot prefix="move-" />
      <div class="row end">
        <button type="button" onclick={() => (open = false)}>Close</button>
        <button type="button" class="primary" disabled={!ready || sending} onclick={go}>{sending ? "Sending…" : "Make it move"}</button>
      </div>
    </div>
  {/if}
  {#if problem}<p class="problem" role="alert">{problem}</p>{/if}
</div>

<style>
  .move {
    font-size: 0.86rem;
  }
  .panel {
    display: grid;
    gap: 0.5rem;
    padding: 0.7rem;
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: var(--panel);
  }
  .panel > :global(.stage + .stage) {
    margin-top: 0;
  }
  .row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem 0.6rem;
  }
  .end {
    justify-content: flex-end;
  }
  .on {
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--accent);
  }
  textarea {
    width: 100%;
    padding: 0.5rem 0.6rem;
    border: 1px solid var(--line);
    border-radius: 7px;
    background: var(--bg);
    color: var(--text);
    font: inherit;
    resize: vertical;
  }
  .file {
    padding: 0.35rem 0.8rem;
    border: 1px solid var(--line);
    border-radius: 7px;
    background: #242436;
    cursor: pointer;
  }
  .file:hover {
    border-color: #55557e;
  }
  .file:focus-within {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }
  .file input {
    position: absolute;
    opacity: 0;
    width: 1px;
    height: 1px;
  }
  .name {
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .start {
    display: grid;
    grid-template-columns: 7rem minmax(0, 1fr);
    align-items: center;
    font-variant-numeric: tabular-nums;
  }
  p {
    margin: 0;
    font-size: 0.8rem;
    color: var(--muted);
  }
  .problem {
    margin-top: 0.4rem;
    color: #ff9c92;
    overflow-wrap: anywhere;
  }
</style>
