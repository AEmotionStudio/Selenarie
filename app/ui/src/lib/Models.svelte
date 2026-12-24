<script lang="ts">
  import { SvelteSet } from "svelte/reactivity";
  import { chooseFolder, chooseModels, stopDownload, type Download, type Model, type ModelList } from "./api";

  // Which models to use: those for commercial use on one side, the others on the other. Only the others ask for a licence.
  let { list, download, onlist, onsaved, onclose }: { list: ModelList; download: Download | null; onlist: (l: ModelList) => void; onsaved: (d: Download) => void; onclose: () => void } = $props();

  const models = $derived(list.models);
  const byId = $derived(new Map(models.map((m) => [m.id, m])));
  const offered = $derived(models.filter((m) => m.files.length));
  const fits = (m: Model) => !m.unfit;
  const inSet = (name: string) => offered.filter((m) => fits(m) && m.sets.includes(name)).map((m) => m.id);

  // What the user ticked; `picked` adds what those models need. The first time, the smallest set is ticked.
  // svelte-ignore state_referenced_locally
  const ticked = new SvelteSet<string>(list.answered ? offered.filter((m) => m.using && fits(m)).map((m) => m.id) : inSet("small"));
  const agreed = new SvelteSet<string>();
  let saving = $state(false);
  let problem = $state("");

  function family(ids: Iterable<string>): Set<string> {
    const all = new Set(ids);
    for (const id of all) byId.get(id)?.needs.forEach((n) => all.add(n)); // a Set also visits what is added meanwhile
    return all;
  }
  const picked = $derived(family(ticked));
  const neededBy = (m: Model) => models.filter((o) => o.id !== m.id && ticked.has(o.id) && family([o.id]).has(m.id)).map((o) => o.title);

  function tick(m: Model, on: boolean) {
    if (on) ticked.add(m.id);
    else {
      ticked.delete(m.id);
      agreed.delete(m.id);
    }
  }
  function use(ids: string[]) {
    ticked.clear();
    ids.forEach((id) => ticked.add(id));
    for (const id of [...agreed]) if (!family(ids).has(id)) agreed.delete(id);
  }
  const isSet = (name: string) => {
    const wanted = family(inSet(name));
    return wanted.size === picked.size && [...wanted].every((id) => picked.has(id));
  };

  const steps = (side: Model[]) => {
    const found = new Map<string, Model[]>();
    for (const m of side) found.set(m.step, [...(found.get(m.step) ?? []), m]);
    return [...found];
  };
  const commercial = $derived(steps(offered.filter((m) => !m.asks)));
  const restricted = $derived(steps(offered.filter((m) => m.asks)));

  const chosen = $derived(models.filter((m) => picked.has(m.id)));
  const unanswered = $derived(chosen.filter((m) => m.asks && !m.accepted && !agreed.has(m.id)));
  const missing = $derived(chosen.filter((m) => !m.installed));
  const newer = $derived(chosen.some((m) => m.outdated) || (chosen.length > 0 && list.programs_waiting));
  const gb = $derived(missing.reduce((sum, m) => sum + m.size_gb, 0));
  // One after the other is set up, so only the largest of these counts.
  const passing = $derived(Math.max(0, ...missing.map((m) => (m.peak_gb ?? 0) - m.size_gb)));
  const programsFor = (missing: Model[]) => {
    const own = new Map(missing.flatMap((m) => (m.programs ? [[m.programs.folder, m.programs.gb] as const] : [])));
    return list.programs_gb + [...own.values()].reduce((a, b) => a + b, 0);
  };
  const programs = $derived(chosen.length ? programsFor(missing) : 0);
  const tooBig = $derived(list.free_gb != null && gb + programs > 0 && gb + programs + passing + 5 > list.free_gb);
  /** What a ready-made choice still takes on the disk, with its programs. */
  const left = (name: string) => {
    const set = family(inSet(name));
    const missing = models.filter((m) => set.has(m.id) && !m.installed);
    const all = missing.reduce((sum, m) => sum + m.size_gb, 0) + programsFor(missing);
    return all > 0.05 ? size(all) : "on this computer";
  };
  const GROUPS: Record<string, string> = { cutout: "the cut-out", splat: "the splat" };
  const without = $derived(Object.keys(GROUPS).filter((g) => models.some((m) => m.group === g) && !chosen.some((m) => m.group === g)));

  const size = (n: number) => (n < 0.95 ? `${Math.max(1, Math.round(n * 1000))} MB` : `${n.toFixed(1)} GB`);
  const day = (at: number) => new Date(at * 1000).toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" });

  async function save() {
    saving = true;
    problem = "";
    try {
      const accept = chosen.filter((m) => m.asks && agreed.has(m.id)).map((m) => m.id);
      onsaved(await chooseModels([...picked], accept));
      if (!missing.length && !newer) onclose();
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    } finally {
      saving = false;
    }
  }

  async function stop() {
    try {
      await stopDownload();
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    }
  }

  const comfyui = $derived(list.comfyui);
  // svelte-ignore state_referenced_locally
  let folder = $state(list.comfyui.chosen ? (list.comfyui.place ?? "") : "");
  // svelte-ignore state_referenced_locally
  let shown = $state(!!list.comfyui.problem);
  let looking = $state(false);
  let refused = $state("");
  let field = $state<HTMLInputElement>();

  async function look(place: string) {
    looking = true;
    refused = "";
    try {
      const now = await chooseFolder(place);
      folder = now.comfyui.chosen ? (now.comfyui.place ?? "") : "";
      onlist(now);
      if (!place) field?.focus(); // the button that was pressed is gone
    } catch (error) {
      refused = error instanceof Error ? error.message : String(error);
    } finally {
      looking = false;
    }
  }

  const open = (dialog: HTMLDialogElement) => dialog.showModal();
</script>

{#snippet card(m: Model)}
  {@const needs = picked.has(m.id) ? neededBy(m) : []}
  <li class:picked={picked.has(m.id)}>
    <label class="head">
      <input type="checkbox" checked={picked.has(m.id)} disabled={needs.length > 0 || !!m.unfit} onchange={(e) => tick(m, e.currentTarget.checked)} />
      <strong>{m.title}</strong>
      <span class="size">{m.installed ? "On this computer" : size(m.size_gb)}</span>
    </label>
    <p>{m.use}</p>
    <p class="terms"><a href={m.url} target="_blank" rel="noreferrer">{m.licence}</a></p>
    {#if m.unfit}<p class="limits">{m.unfit}</p>{/if}
    {#if m.note}<p class={m.terms === "open" ? "terms" : "limits"}>{m.note}</p>{/if}
    {#if m.instead}<p><b>For commercial work:</b> {m.instead}</p>{/if}
    {#if needs.length}<p class="terms">Needed by {needs.join("; ")}.</p>{/if}
    {#if m.asks && picked.has(m.id)}
      {#if m.accepted}
        <p class="terms">You accepted this licence on {day(m.accepted)}.</p>
      {:else}
        <label class="agree">
          <input type="checkbox" checked={agreed.has(m.id)} onchange={(e) => (e.currentTarget.checked ? agreed.add(m.id) : agreed.delete(m.id))} />
          <span>I have read its licence and accept it{m.licence.startsWith("Its page names none") ? ": none is named, so I will not use it commercially" : ""}.</span>
        </label>
      {/if}
    {/if}
  </li>
{/snippet}

{#snippet side(groups: [string, Model[]][])}
  {#each groups as [step, list] (step)}
    <h4>{step}</h4>
    <ul>{#each list as m (m.id)}{@render card(m)}{/each}</ul>
  {/each}
{/snippet}

<dialog use:open {onclose} aria-labelledby="models-title">
  <header>
    <div>
      <h2 id="models-title">Models</h2>
      <p>Selenarie comes without models. Tick the ones you want; jobs use only those. You can come back here at any time.</p>
    </div>
    <button type="button" onclick={onclose}>{list.answered ? "Close" : "Decide later"}</button>
  </header>

  <div class="body">
    {#each list.computer as why}<p class="limits">{why}</p>{/each}
    <div class="sets" role="group" aria-label="Ready-made choices">
      <button type="button" class:on={isSet("small")} onclick={() => use(inSet("small"))}>Small start <small>{left("small")}</small></button>
      <button type="button" class:on={isSet("commercial")} onclick={() => use(inSet("commercial"))}>Commercial set <small>{left("commercial")}</small></button>
      <button type="button" class:on={isSet("best")} onclick={() => use(inSet("best"))}>Best quality, with non-commercial models <small>{left("best")}</small></button>
      <button type="button" class:on={!picked.size} onclick={() => use([])}>None</button>
    </div>
    <p class="terms hint">The small start makes splats from photos. People, heads, places, movement and drawing from words have models of their own below.</p>
    <details class="comfyui" bind:open={shown}>
      <summary>Models you already have in ComfyUI <small>{comfyui.files.length ? `${comfyui.files.length} found` : "none found"}</small></summary>
      <p>Selenarie also uses the model files of your ComfyUI, so they are not downloaded again. It only reads them and changes nothing there. The folders in its <code>extra_model_paths.yaml</code> count too.</p>
      {#if comfyui.place && !comfyui.fixed}<p>{comfyui.chosen ? "Your choice" : "Found by itself"}: <code>{comfyui.place}</code></p>{/if}
      {#if comfyui.fixed}
        <p>Named when Selenarie was started, with MAIN_COMFY_MODELS: <code>{comfyui.place}</code></p>
      {:else}
        <form onsubmit={(e) => (e.preventDefault(), look(folder))}>
          <label for="comfyui-folder">{comfyui.place ? "Use another one" : "The folder of your ComfyUI"}</label>
          <input id="comfyui-folder" type="text" bind:this={field} bind:value={folder} placeholder="/home/you/ComfyUI" spellcheck="false" autocomplete="off" />
          <button type="submit" disabled={looking || !folder.trim()}>{looking ? "Looking…" : "Use this folder"}</button>
          {#if comfyui.chosen}<button type="button" disabled={looking} onclick={() => look("")}>Forget it</button>{/if}
        </form>
      {/if}
      {#if refused}<p class="error" role="alert">{refused}</p>{/if}
      <div role="status">
        {#if comfyui.problem}<p class="limits">{comfyui.problem}</p>{/if}
        {#if comfyui.files.length}
          <p class="terms">Found in {comfyui.place}: {comfyui.files.join(", ")}.</p>
        {:else if comfyui.place && !comfyui.problem}
          <p class="terms">None of the files Selenarie uses are in {comfyui.place}. Other versions of the same models do not count.</p>
        {/if}
      </div>
    </details>
    <div class="sides">
      <section aria-labelledby="models-commercial">
        <h3 id="models-commercial">For commercial use</h3>
        <p class="terms">Open source or licensed for commercial use. Nothing to accept here, but the licences still apply; limits are marked in yellow.</p>
        {@render side(commercial)}
      </section>
      <section class="restricted" aria-labelledby="models-restricted">
        <h3 id="models-restricted">Non-commercial or research only</h3>
        <p class="terms">Do not sell what these make unless you have a licence from the publisher. Each one asks you to accept its licence.</p>
        {@render side(restricted)}
      </section>
    </div>
  </div>

  <footer>
    {#if download?.running}
      <div class="progress" role="status">
        <strong>{download.title}</strong>
        <span>{download.waiting ? "Waits until the running job is done." : `${download.left} left`}</span>
        <progress value={download.fraction ?? undefined} max="1"></progress>
        {#if download.line && !download.waiting}<small>{download.line}</small>{/if}
      </div>
    {/if}
    {#if download?.failed.length}
      <div class="failed" role="alert">
        {#each download.failed as f}<p><strong>{f.title}</strong> could not be set up: {f.why}</p>{/each}
        <p>Everything that was printed is in <code>models/setup.log</code>. Save again to retry.</p>
      </div>
    {/if}
    {#if without.length}<p class="limits">No model for {without.map((g) => GROUPS[g]).join(", ")}. Jobs cannot run without one.</p>{/if}
    {#if tooBig}<p class="limits">That does not fit on this disk with room to work: {list.free_gb?.toFixed(0)} GB are free.</p>{/if}
    {#if problem}<p class="error" role="alert">{problem}</p>{/if}
    <div class="go">
      <span>
        {#if unanswered.length}
          Accept the licence of {unanswered.map((m) => m.title).join("; ")} first, or untick {unanswered.length > 1 ? "them" : "it"}.
        {:else if missing.length}
          To download: {missing.map((m) => m.title).join("; ")}{programs ? `; and up to ${size(programs)} of programs` : ""}.{passing > 0.5 ? ` For a while it takes ${size(passing)} more on the disk.` : ""}
        {:else if newer}
          There are newer programs for your models.
        {:else if picked.size}
          Everything you ticked is on this computer.
        {/if}
      </span>
      {#if download?.running}<button type="button" onclick={stop}>Stop download</button>{/if}
      <button type="button" class="primary" disabled={saving || unanswered.length > 0} onclick={save}>
        {download?.running ? "Save" : missing.length ? `Save and download ${size(gb + programs)}` : newer ? "Save and update" : "Save"}
      </button>
    </div>
  </footer>
</dialog>

<style>
  dialog {
    flex-direction: column;
    width: min(76rem, calc(100vw - 2rem));
    height: calc(100vh - 2rem);
    max-width: none;
    max-height: none;
    padding: 0;
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: var(--bg);
    color: var(--text);
  }
  dialog[open] {
    display: flex;
  }
  dialog::backdrop {
    background: rgb(0 0 0 / 0.6);
  }
  header,
  footer {
    padding: 0.8rem 1.1rem;
    background: var(--panel);
  }
  header {
    display: flex;
    justify-content: space-between;
    align-items: start;
    gap: 1rem;
    border-bottom: 1px solid var(--line);
  }
  header button {
    flex: none;
  }
  footer {
    display: grid;
    gap: 0.5rem;
    border-top: 1px solid var(--line);
    font-size: 0.86rem;
  }
  h2,
  h3,
  p {
    margin: 0;
  }
  h2 {
    font-size: 1.15rem;
  }
  h3 {
    font-size: 1rem;
  }
  h4 {
    margin: 1rem 0 0.4rem;
    font-size: 0.82rem;
    color: var(--muted);
  }
  header p {
    font-size: 0.86rem;
    color: var(--muted);
  }
  .body {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    padding: 0.9rem 1.1rem 1.2rem;
  }
  .sets {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin: 0.2rem 0 1rem;
  }
  .sets .on {
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--accent);
  }
  .sets small {
    margin-left: 0.3rem;
    color: var(--muted);
  }
  .hint {
    margin: -0.6rem 0 1rem;
  }
  .comfyui {
    margin: 0 0 1rem;
    padding: 0.55rem 0.7rem;
    border: 1px solid var(--line);
    border-radius: 8px;
    background: var(--panel);
    font-size: 0.84rem;
  }
  .comfyui summary {
    cursor: pointer;
  }
  .comfyui small {
    margin-left: 0.3rem;
    color: var(--muted);
  }
  .comfyui p,
  .comfyui form {
    margin-top: 0.5rem;
    overflow-wrap: anywhere;
  }
  .comfyui form {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
  }
  .comfyui input {
    flex: 1;
    min-width: 14rem;
  }
  .sides {
    display: grid;
    grid-template-columns: minmax(0, 3fr) minmax(0, 2fr);
    gap: 1.6rem;
    align-items: start;
  }
  .restricted {
    padding-left: 1.6rem;
    border-left: 1px solid var(--line);
  }
  ul {
    display: grid;
    gap: 0.45rem;
    margin: 0;
    padding: 0;
    list-style: none;
  }
  li {
    display: grid;
    gap: 0.2rem;
    padding: 0.55rem 0.7rem;
    border: 1px solid var(--line);
    border-radius: 8px;
    background: var(--panel);
    font-size: 0.84rem;
  }
  li.picked {
    border-color: var(--accent);
  }
  .head {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.92rem;
    cursor: pointer;
  }
  .head strong {
    flex: 1;
    min-width: 0;
  }
  .size,
  .terms {
    font-size: 0.8rem;
    color: var(--muted);
  }
  .limits {
    font-size: 0.82rem;
    color: var(--gold);
  }
  .agree {
    display: flex;
    gap: 0.5rem;
    align-items: start;
    margin-top: 0.3rem;
    padding: 0.45rem 0.6rem;
    border-radius: 6px;
    background: var(--accent-soft);
    cursor: pointer;
  }
  .agree input {
    margin-top: 0.2rem;
  }
  .progress {
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 0.15rem 0.7rem;
  }
  .progress span,
  .progress small {
    color: var(--muted);
  }
  .progress progress,
  .progress small {
    grid-column: 1 / -1;
    width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .failed,
  .error {
    color: #ff9c92;
    overflow-wrap: anywhere;
  }
  .go {
    display: flex;
    align-items: center;
    gap: 0.6rem;
  }
  .go span {
    flex: 1;
    max-height: 4.4em;
    overflow-y: auto;
  }
  .go button {
    flex: none;
  }
  @media (max-width: 800px) {
    .sides {
      grid-template-columns: minmax(0, 1fr);
    }
    .restricted {
      padding: 1.2rem 0 0;
      border-left: 0;
      border-top: 1px solid var(--line);
    }
    .go {
      flex-wrap: wrap;
    }
    .go span {
      flex-basis: 100%;
    }
  }
</style>
