<script lang="ts">
  import { untrack } from "svelte";
  import Settings from "./Settings.svelte";
  import { bulkyOf, cancelJob, continueJob, deleteJob, fileUrl, fitting, formatBytes, formatSeconds, isScene, ownVideo, PEOPLE, photoOf, renameJob, rerunJob, runs, slimJob, swapPrevious, type Job, type Manifest, type Params } from "./api";

  let {
    job,
    stages,
    selected,
    now,
    bytes,
    onselect,
    onchange,
  }: {
    job: Job;
    stages: Manifest[];
    selected: boolean;
    now: number;
    /** Disk space the job's folder uses, when known. */
    bytes?: number;
    onselect: () => void;
    /** Called after something that changes disk use. */
    onchange?: () => void;
  } = $props();

  const labels: Record<string, string> = {
    pending: "Not started",
    queued: "Waiting",
    running: "Running",
    done: "Done",
    review: "Your turn",
    failed: "Failed",
    cancelled: "Cancelled",
  };

  const active = $derived(job.status === "queued" || job.status === "running");
  const thumbnail = $derived.by(() => {
    const image = photoOf(job);
    const poster = job.stages.render?.outputs.poster;
    if (!image) return poster ? fileUrl(job.id, poster) : null;
    // A picture drawn from a description exists only once its stage has made it.
    if (image.startsWith("concept/") && !job.stages.concept?.outputs.image) return null;
    return fileUrl(job.id, image);
  });
  // A still splat has no steps for moving, and a job made from a photo never draws a picture: those are left out.
  const listed = (m: Manifest) => (m.switch || m.with || m.name === "concept" ? runs(m, job.params) && !job.stages[m.name]?.skipped : true);
  /** Another seed changes nothing in a video of the user's own, nor in a person or the moments of a scene. */
  const hasSeed = (m: Manifest) => m.settings.some((s) => s.key === "seed") && !(m.name === "drive" && ownVideo(job.params)) && !(m.name === "motion" && isScene(job.params)) && !(m.name === "splat" && job.params.splat?.model === PEOPLE);
  // Finished, but a stage has a doubt about its result: say so instead of a plain "Done".
  const doubtful = $derived(job.status === "done" && stages.some((m) => job.stages[m.name]?.warnings?.length));
  // What the licences of the models that made it allow.
  const used = $derived([...new Map(stages.flatMap((m) => (job.stages[m.name]?.status === "done" ? (job.stages[m.name].models ?? []) : [])).map((x) => [x.id, x])).values()]);
  const limited = $derived(used.filter((x) => x.terms === (used.some((y) => y.terms === "noncommercial") ? "noncommercial" : "conditions")));
  let confirmDelete = $state(false);
  let confirmSlim = $state(false);
  let renaming = $state(false);
  let newName = $state("");
  // Large files of a movement can be made again. The version from before the last rerun cannot: that one is asked about.
  const bulky = $derived(bulkyOf(job, stages));
  const canSlim = $derived(!active && job.status !== "review" && (!!job.previous || bulky.length > 0));

  async function rename() {
    const name = newName.trim();
    renaming = false;
    if (name && name !== job.name) await attempt(() => renameJob(job.id, name));
  }

  // Why the last click was refused, shown on the card itself.
  let refused = $state("");
  async function attempt(action: () => Promise<unknown>) {
    refused = "";
    try {
      await action();
    } catch (error) {
      refused = error instanceof Error ? error.message : String(error);
    }
  }

  // The question is about the version there is now; it goes when a rerun starts or that version does.
  const old = $derived(canSlim && job.previous ? job.stages[job.previous.from]?.started ?? 0 : null);
  $effect(() => {
    void old;
    return () => (confirmSlim = false);
  });
  function slim() {
    confirmSlim = false;
    return attempt(async () => {
      await slimJob(job.id);
      onchange?.();
    });
  }

  function rerun(from: string, newSeed: boolean) {
    let params: Params | undefined;
    if (newSeed) {
      const stage = stages.find((m) => m.name === from);
      if (stage?.settings.some((s) => s.key === "seed")) {
        const old = { ...(job.params[from] ?? {}) };
        // File wiring stays on the server; only send plain settings back. The server drops cuts made on the old splat.
        for (const s of stage.settings) if (s.type === "path" || s.hidden) delete old[s.key];
        params = { [from]: { ...old, seed: Math.floor(Math.random() * 1_000_000) } };
      }
    }
    return attempt(() => rerunJob(job.id, from, params));
  }

  // Changing the settings of a finished job. Only what differs is sent, and the job runs again from the first stage
  // that changed. Files stay out of it: the server keeps those.
  let editing = $state(false);
  let edited = $state<Params>({});
  const editable = $derived(
    stages
      .filter((m) => job.stages[m.name] && listed(m))
      .map((m) => (m.name === "concept" ? { ...m, settings: m.settings.filter((s) => s.key !== "enabled") } : fitting(m, job.params))),
  );
  function chosen(m: Manifest, values: Params, hidden = false): Record<string, unknown> {
    const own = values[m.name] ?? {};
    return Object.fromEntries(
      m.settings.filter((s) => s.type !== "path" && !!s.hidden === hidden && own[s.key] !== undefined && own[s.key] !== s.default).map((s) => [s.key, own[s.key]]),
    );
  }
  const changes = $derived(editable.filter((m) => JSON.stringify(chosen(m, edited)) !== JSON.stringify(chosen(m, job.params))));

  // What the form was filled with. When a step of the job got other settings elsewhere, the form takes those over.
  let copied: Record<string, string> = {};
  function fill() {
    for (const m of editable) {
      const now = JSON.stringify(chosen(m, job.params));
      if (copied[m.name] === now) continue;
      copied[m.name] = now;
      edited[m.name] = JSON.parse(now);
    }
  }
  $effect(() => {
    if (editing && job.params && editable) untrack(fill);
  });
  function edit() {
    copied = {};
    edited = {};
    fill();
    editing = true;
  }
  async function runChanged() {
    // Settings that the form does not show, such as cuts made by hand, stay as the job has them now.
    const params = Object.fromEntries(changes.map((m) => [m.name, { ...chosen(m, job.params, true), ...chosen(m, edited) }]));
    await attempt(async () => {
      await rerunJob(job.id, changes[0].name, params);
      editing = false;
    });
  }
</script>

<article class="card" class:selected>
  <button type="button" class="head" onclick={onselect} aria-pressed={selected}>
    {#if thumbnail}<img src={thumbnail} alt="" />{/if}
    <span class="name">{job.name}</span>
    <span class="chip {doubtful ? 'review' : job.status}">{doubtful ? "Done, please check" : labels[job.status]}</span>
  </button>

  <ol>
    {#each stages as m (m.name)}
      {@const s = job.stages[m.name]}
      {#if s && listed(m)}
        <li>
          <div class="row">
            <span class="stage">{m.title}</span>
            <span class="state {s.status}">
              {#if s.status === "running" && s.started}
                {formatSeconds(now / 1000 - s.started)}
              {:else if s.status === "done" && (s.skipped || (Object.keys(s.outputs).length === 0 && (s.seconds ?? 0) < 2))}
                Skipped
              {:else if s.status === "done" && s.reused}
                Unchanged
              {:else if (s.status === "done" || s.status === "review") && s.seconds != null}
                {formatSeconds(s.seconds)}
              {:else}
                {labels[s.status]}
              {/if}
            </span>
          </div>
          {#if s.status === "running"}
            <progress max="1" value={s.fraction ?? undefined}></progress>
            {#if s.message}<p class="message">{s.message}</p>{/if}
          {/if}
          {#if s.error}<p class="error">{s.error}</p>{/if}
          {#if m.name === "drive" && s.outputs.video && (s.status === "done" || s.status === "review")}
            <!-- svelte-ignore a11y_media_has_caption -->
            {#key s.started}<video src={`${fileUrl(job.id, s.outputs.video)}?v=${s.started ?? 0}`} aria-label="Driving video" controls loop muted playsinline preload="metadata"></video>{/key}
          {/if}
          {#each s.warnings ?? [] as warning}<p class="doubt">{warning}</p>{/each}
          {#if !active && s.status !== "pending" && job.status !== "review"}
            <div class="again">
              <button type="button" class="link" onclick={() => rerun(m.name, false)}>Run again from here</button>
              {#if hasSeed(m)}
                <button type="button" class="link" onclick={() => rerun(m.name, true)}>…with a new seed</button>
              {/if}
            </div>
          {/if}
        </li>
      {/if}
    {/each}
  </ol>
  {#if used.length > limited.length}
    <p class="licence">
      Made with{#each used.filter((x) => !limited.includes(x)) as x, i (x.id)}{i ? ", " : " "}<a href={x.url} target="_blank" rel="noreferrer" title={x.licence}>{x.title}</a>{/each}
    </p>
  {/if}
  {#if limited.length}
    <p class="licence" class:not={limited[0].terms === "noncommercial"}>
      Made with models {limited[0].terms === "noncommercial" ? "for non-commercial use only" : "that allow commercial use with conditions"}:
      {#each limited as x, i (x.id)}{i ? ", " : " "}<a href={x.url} target="_blank" rel="noreferrer" title={x.licence}>{x.title}</a>{/each}
    </p>
  {/if}

  {#if job.status === "review"}
    {@const paused = stages.find((m) => job.stages[m.name]?.status === "review")}
    <div class="approve">
      <p>{paused?.pause?.message ?? "Ready for you to check."}</p>
      <button type="button" class="primary" onclick={() => attempt(() => continueJob(job.id))}>
        {paused?.pause?.accept ?? "Continue"}
      </button>
      {#if paused?.pause?.retry && hasSeed(paused)}
        <button type="button" onclick={() => rerun(paused.name, true)}>{paused.pause.retry}</button>
      {/if}
    </div>
  {/if}

  {#if job.held}<p class="doubt" role="status">{job.held}</p>{/if}
  {#if job.unsaved}<p class="error" role="alert">The last change to this job could not be saved ({job.unsaved}). It will be forgotten when Selenarie stops, unless a later save works.</p>{/if}
  {#if refused && !editing}<p class="error" role="alert">{refused}</p>{/if}
  {#if !active && job.status !== "review" && job.status !== "pending"}
    {#if editing}
      <div class="edit">
        <Settings stages={editable} bind:values={edited} given={{ drive: { source: job.params.drive?.source }, render: { keys: job.params.render?.keys } }} prefix={`${job.id}-`} />
        {#if refused}<p class="error" role="alert">{refused}</p>{/if}
        <div class="actions">
          <button type="button" onclick={() => (editing = false)}>Close</button>
          <button type="button" class="primary" disabled={!changes.length} onclick={runChanged}>
            {changes.length ? `Run again from ${changes[0].title}` : "Nothing changed yet"}
          </button>
        </div>
      </div>
    {:else}
      <div class="again">
        <button type="button" class="link" onclick={edit}>Change settings</button>
      </div>
    {/if}
    {#if job.previous}
      <div class="again">
        <button type="button" class="link" title="Exchanges the results with the version from before the last rerun. Click again to come back." onclick={() => attempt(() => swapPrevious(job.id))}>Switch to the other version</button>
      </div>
    {/if}
  {/if}

  {#if renaming}
    <form class="rename" onsubmit={(e) => { e.preventDefault(); rename(); }}>
      <!-- svelte-ignore a11y_autofocus -->
      <input type="text" bind:value={newName} maxlength="80" aria-label="Job name" autofocus onkeydown={(e) => e.key === "Escape" && (renaming = false)} />
      <button type="submit">Save</button>
    </form>
  {/if}

  <div class="actions">
    {#if bytes != null}<span class="size">{formatBytes(bytes)}</span>{/if}
    {#if !renaming && !confirmDelete && !confirmSlim}
      <button type="button" class="link" onclick={() => { newName = job.name; renaming = true; }}>Rename</button>
    {/if}
    {#if canSlim && confirmSlim}
      <span>Delete the version from before the last rerun{bulky.length ? ", and large files that can be made again" : ""}?</span>
      <button type="button" class="danger" onclick={slim}>Delete</button>
      <button type="button" onclick={() => (confirmSlim = false)}>Keep</button>
    {:else if canSlim && !confirmDelete}
      <button
        type="button"
        class="link"
        title={bulky.length ? `Deletes ${job.previous ? "the version from before the last rerun, and " : ""}large files that can be made again: ${bulky.join(", ")}.` : "Deletes the version from before the last rerun. The one you see stays."}
        onclick={() => (job.previous ? (confirmSlim = true) : slim())}>Free space</button
      >
    {/if}
    {#if active}
      <button type="button" onclick={() => attempt(() => cancelJob(job.id))}>Cancel</button>
    {:else if confirmSlim && canSlim}
      <!-- one question at a time -->
    {:else if confirmDelete}
      <span>Delete this job and its files?</span>
      <button type="button" class="danger" onclick={() => attempt(async () => { await deleteJob(job.id); onchange?.(); })}>Delete</button>
      <button type="button" onclick={() => (confirmDelete = false)}>Keep</button>
    {:else}
      <button type="button" onclick={() => (confirmDelete = true)}>Delete</button>
    {/if}
  </div>
</article>

<style>
  .card {
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: var(--panel);
    padding: 0.6rem;
  }
  .card.selected {
    border-color: var(--accent);
  }
  .head {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    width: 100%;
    padding: 0;
    border: 0;
    background: none;
    color: inherit;
    text-align: left;
  }
  .head img {
    width: 44px;
    height: 44px;
    object-fit: cover;
    border-radius: 6px;
    background: #fff;
  }
  .name {
    flex: 1;
    min-width: 0;
    font-weight: 600;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .chip {
    font-size: 0.72rem;
    padding: 0.1rem 0.5rem;
    border-radius: 999px;
    background: var(--line);
    white-space: nowrap;
  }
  .chip.running,
  .chip.queued {
    background: var(--accent-soft);
    color: var(--accent);
  }
  .chip.review {
    background: #4a3d16;
    color: #ffd479;
  }
  .approve {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.6rem;
    padding: 0.6rem;
    border-radius: 8px;
    background: #2a2618;
    font-size: 0.84rem;
  }
  .approve p {
    flex-basis: 100%;
    margin: 0;
  }
  .chip.done {
    background: #1f3b2a;
    color: #7fd69b;
  }
  .chip.failed {
    background: #47211f;
    color: #ff9c92;
  }
  ol {
    list-style: none;
    margin: 0.6rem 0 0;
    padding: 0;
  }
  li + li {
    margin-top: 0.4rem;
  }
  .row {
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.86rem;
  }
  .state {
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .state.failed {
    color: #ff9c92;
  }
  progress {
    width: 100%;
    height: 6px;
    margin-top: 0.25rem;
    accent-color: var(--accent);
  }
  video {
    display: block;
    width: 100%;
    max-height: 11rem;
    margin-top: 0.3rem;
    border-radius: 6px;
    background: #808080;
  }
  .message,
  .licence {
    margin: 0.4rem 0 0;
    font-size: 0.78rem;
    color: var(--muted);
  }
  .licence.not {
    color: #ffd479;
  }
  .licence a {
    color: inherit;
  }
  .doubt,
  .error {
    margin: 0.2rem 0 0;
    font-size: 0.78rem;
    color: var(--muted);
    overflow-wrap: anywhere;
  }
  .error {
    color: #ff9c92;
  }
  .doubt {
    color: #ffd479;
  }
  .doubt::first-letter {
    text-transform: uppercase;
  }
  .again {
    display: flex;
    gap: 0.75rem;
    font-size: 0.78rem;
  }
  .edit {
    margin-top: 0.6rem;
  }
  .rename {
    display: flex;
    gap: 0.4rem;
    margin-top: 0.6rem;
  }
  .rename input {
    flex: 1;
    min-width: 0;
  }
  .size {
    margin-right: auto;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .actions {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 0.5rem;
    margin-top: 0.6rem;
    font-size: 0.82rem;
  }
</style>
