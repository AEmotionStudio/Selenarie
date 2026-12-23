<script lang="ts">
  import { getContext, onDestroy, tick } from "svelte";
  import Settings from "./Settings.svelte";
  import { addFile, fileUrl, fitting, HEADS, ownVideo, PEOPLE, rerunJob, runs, sameVideo, type Job, type Manifest, type Params } from "./api";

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
  type Mode = "words" | "voice" | "video";
  let mode = $state<Mode>("words");
  let words = $state("");
  let file = $state<File | null>(null);
  let recording = $state<File | null>(null);
  let start = $state(0);
  let values = $state<Params>({});
  let cannot = $state("");
  let sending = $state(false);
  let problem = $state("");
  // Sent already, so that trying again after a refusal does not send it twice.
  const sent = new Map<File, string>();

  const earlier = (key: string) => (typeof job.params.drive?.[key] === "string" ? (job.params.drive[key] as string) : null);
  const before = $derived(earlier("video"));
  const said = $derived(earlier("voice"));
  // A person has joints that can turn; everything else follows a film.
  const person = $derived(job.params.splat?.model === PEOPLE);
  const jointed = $derived(!!job.stages.splat?.outputs.skeleton && drive.settings.some((s) => s.key === "follow"));
  // A head has a face that can talk, and nothing else moves it.
  const talks = $derived(!!job.stages.splat?.outputs.face);
  const usual = $derived(talks ? "face" : jointed ? "skeleton" : "film");
  const follow = $derived(talks ? "face" : String(values.drive?.follow ?? usual));
  const bones = $derived(jointed && follow === "skeleton");
  // The splat stands in the video's place beside it only when it has to start in the same pose.
  const free = $derived(bones || talks);
  const given = $derived<Params>({
    drive: { source: mode, video: file ? null : before, follow },
    cutout: { image: job.params.cutout?.image },
    splat: { model: jointed ? PEOPLE : talks ? HEADS : null },
  });
  const same = $derived(sameVideo(given));
  const at = $derived(same ? Number(job.params.cutout?.start ?? 0) : start);
  const src = $derived(file ?? (before ? fileUrl(job.id, before) : null));
  // A face is read in seconds, so all of a short video can be followed.
  const FACE_SECONDS = 20;
  const usually = $derived<Record<string, unknown>>({ follow: usual, ...(talks && mode === "video" ? { seconds: FACE_SECONDS } : {}) });
  const own = $derived([drive, motion].flatMap((m) => (m ? [fitting({ ...m, settings: m.settings.map((s) => (s.key in usually ? { ...s, default: usually[s.key] } : s)) }, given)] : [])));
  const ready = $derived(mode === "words" ? words.trim().length > 0 : mode === "voice" ? !!(recording ?? said) : !!src);
  const ways = $derived<[Mode, string][]>(talks ? [["words", "Say these words"], ["voice", "Follow a voice"], ["video", "Follow a face"]] : [["words", "Say it in words"], ["video", "Follow a video"]]);

  $effect(() => {
    pose = open && mode === "video" && src && !free ? { src, at } : null;
  });
  onDestroy(() => (pose = null));

  /** The job's settings of a stage. Files stay on the server, which keeps them by itself. */
  const kept = (m: Manifest) => Object.fromEntries(Object.entries(job.params[m.name] ?? {}).filter(([key]) => m.settings.find((s) => s.key === key)?.type !== "path"));

  function show() {
    mode = ownVideo(job.params) ? "video" : talks && job.params.drive?.source === "voice" ? "voice" : "words";
    words = String(job.params.drive?.words ?? "");
    start = Number(job.params.drive?.start ?? 0);
    file = recording = null;
    values = $state.snapshot(Object.fromEntries([drive, motion].flatMap((m) => (m ? [[m.name, kept(m)]] : [])))) as Params;
    // The server's own default is a film.
    const was = moving ? (values.drive?.follow ?? "film") : usual;
    delete values.drive?.follow;
    if (talks && (!moving || Number(values.drive?.seconds) === FACE_SECONDS)) delete values.drive?.seconds;
    if (jointed && was !== usual) values.drive = { ...values.drive, follow: was };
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
      const chosen: Record<string, unknown> = { ...values.drive, follow, source: mode };
      if (mode === "words") return { ...values, drive: { ...chosen, words: words.trim() } };
      const next = mode === "voice" ? recording : file;
      if (next && !sent.has(next)) sent.set(next, await addFile(job.id, mode, next));
      const path = next ? { [mode]: sent.get(next) } : {};
      if (mode === "voice") return { ...values, drive: { ...chosen, start: 0, ...path } };
      return { ...values, drive: { ...(talks ? { seconds: FACE_SECONDS } : {}), ...chosen, start, ...path } };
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
        {#each ways as [value, label] (value)}
          <button type="button" class:on={mode === value} aria-pressed={mode === value} onclick={() => (mode = value)}>{label}</button>
        {/each}
      </div>
      {#if mode === "words"}
        <textarea
          bind:value={words}
          rows="2"
          maxlength="1000"
          aria-label={talks ? "What it says" : "What it does"}
          placeholder={talks ? "Good evening. It is lovely to see you all here." : "It walks slowly forward, swinging its arms"}
          onkeydown={(e) => {
            if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && ready && !sending) go();
          }}
        ></textarea>
        {#if talks}
          <p>The words are spoken by a computer voice, in English, and the face moves with them. Takes a few seconds; choose the voice below.</p>
        {:else if bones}
          <p>What the person does, in a sentence. The joints are turned for it, which takes less than a minute.</p>
        {:else}
          <p>One movement, in one sentence. A video is made of it first, and the splat follows that.</p>
        {/if}
      {:else if mode === "voice"}
        <div class="row">
          <label class="file">
            <input
              type="file"
              accept=".wav,.mp3,.m4a,.ogg,.opus,.flac,.webm,.mp4,.mov"
              onchange={(e) => {
                recording = e.currentTarget.files?.[0] ?? recording;
                e.currentTarget.value = "";
              }}
            />
            {recording || said ? "Choose another recording" : "Choose a recording"}
          </label>
          {#if recording}<span class="name" title={recording.name}>{recording.name}</span>{:else if said}<span>The recording of this job</span>{/if}
        </div>
        <p>The face says what is said in the recording, in any language, and the film gets its sound. One voice without music works best. WAV, MP3, M4A, OGG or FLAC; the first 90 seconds are used.</p>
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
        {#if src && same && free}
          <p>The person was made from this video, so the movement starts at the moment of the photo.</p>
        {:else if src && same}
          <p>The splat was made from this video, so the movement starts at that moment.</p>
        {:else if src && (length || free)}
          <label class="start">
            <span>Start at {start.toFixed(1)} s</span>
            {#if length}
              <input type="range" min="0" max={Math.max(0, Math.floor(length * 10) / 10)} step="0.1" bind:value={start} />
            {:else}
              <input type="number" min="0" step="0.1" aria-label="Start at this second of the video" bind:value={start} />
            {/if}
          </label>
        {/if}
        {#if talks}
          <p>It can show anyone. The head does what the face in it does, and says what is said. One face, large in the picture, mostly from the front. MP4, MOV, WebM or GIF, up to 1 GB.</p>
        {:else if bones}
          <p>It can show anyone, in any pose. The whole body should be in view. MP4, MOV, WebM or GIF, up to 1 GB.</p>
        {:else if !src}
          <p>MP4, MOV, WebM or GIF, up to 1 GB. The video has to start in the pose of the splat, seen from the same side.</p>
        {/if}
      {/if}
      {#if person && !jointed}<p>This person was made before people had a skeleton to follow. Run the job again from Splat to get much better movements.</p>{/if}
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
