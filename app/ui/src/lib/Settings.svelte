<script lang="ts">
  import { getContext } from "svelte";
  import { blocked, laidOver, runs, type Manifest, type Params, type Setting } from "./api";

  // `values` holds only what the user changed; everything else uses the stage's default.
  // `prefix` keeps the ids apart when the page shows this form more than once.
  // `given`: settings that the page makes in its own way; they only count for what can run.
  let { stages, values = $bindable(), given = {}, prefix = "", cannot = $bindable("") }: { stages: Manifest[]; values: Params; given?: Params; prefix?: string; cannot?: string } = $props();

  const chooseModels = getContext<() => void>("models");

  const shown = (m: Manifest) => m.settings.filter((s) => s.type !== "path" && !s.hidden);

  function current(stage: string, s: Setting): unknown {
    return values[stage]?.[s.key] ?? s.default ?? (s.type === "bool" ? false : "");
  }

  function set(stage: string, s: Setting, raw: unknown) {
    const next = { ...(values[stage] ?? {}) };
    let value: unknown = raw;
    if (s.type === "int" || s.type === "float") {
      const n = typeof raw === "number" ? raw : Number(raw);
      value = raw === "" || Number.isNaN(n) ? undefined : s.type === "int" ? Math.round(n) : n;
    }
    if (value === undefined || value === s.default) delete next[s.key];
    else next[s.key] = value;
    apply(stage, next);
  }

  function apply(stage: string, next: Record<string, unknown>) {
    values = { ...values, [stage]: next };
  }

  // Choices whose model is missing stop a job; the Models window changes that.
  const all = $derived(laidOver(values, given));
  const gaps = $derived(
    stages.filter((m) => runs(m, all)).flatMap((m) => {
      const own = m.unavailable?.["enabled=true"];
      const picked = m.settings
        .filter((s) => s.choices)
        .map((s) => blocked(m, s, all[m.name]?.[s.key] ?? s.default, all[m.name]))
        .find(Boolean);
      const why = own ?? picked;
      return why ? [{ title: m.title, why }] : [];
    }),
  );

  /** What a choice still needs, such as camera positions that are only saved in the viewer once there is a splat. */
  function missing(m: Manifest, s: Setting, choice: unknown): string | undefined {
    const other = s.needs?.[String(choice)];
    if (!other || all[m.name]?.[other]) return undefined;
    return `Needs: ${m.settings.find((o) => o.key === other)?.label ?? other}`;
  }

  // The first stage that cannot run, for whoever shows the start button.
  $effect(() => {
    cannot = gaps[0]?.title ?? "";
  });

  // Settings that are not shown, such as cuts made by hand, are neither counted nor reset here.
  const hiddenOnes = (m: Manifest) => Object.fromEntries(Object.entries(values[m.name] ?? {}).filter(([key]) => !shown(m).some((s) => s.key === key)));
  const changed = (m: Manifest) => Object.keys(values[m.name] ?? {}).length - Object.keys(hiddenOnes(m)).length;
</script>

{#each stages as m (m.name)}
  {#if shown(m).length}
    <details class="stage">
      <summary>
        <span>{m.title} settings</span>
        {#if changed(m)}
          <span class="badge">{changed(m)} changed</span>
          <button
            type="button"
            class="link"
            onclick={(e) => {
              e.preventDefault();
              apply(m.name, hiddenOnes(m));
            }}>Reset</button
          >
        {/if}
      </summary>
      {#if m.description}<p class="about">{m.description}</p>{/if}
      <div class="grid">
        {#each shown(m) as s (s.key)}
          {@const id = `${prefix}${m.name}-${s.key}`}
          <label for={id}>{s.label ?? s.key}</label>
          {#if s.type === "bool"}
            <input {id} type="checkbox" checked={current(m.name, s) === true} onchange={(e) => set(m.name, s, e.currentTarget.checked)} />
          {:else if s.choices}
            <select
              {id}
              value={String(current(m.name, s))}
              onchange={(e) => set(m.name, s, s.type === "string" ? e.currentTarget.value : Number(e.currentTarget.value))}
            >
              {#each s.choices as choice}
                {@const why = blocked(m, s, choice, all[m.name])}
                {@const lacks = missing(m, s, choice)}
                <option value={String(choice)} disabled={!!why || !!lacks} title={why ?? lacks}>{choice}{why ? " (not set up)" : lacks ? " (later)" : ""}</option>
              {/each}
            </select>
          {:else if s.type === "string" || s.type === "colour"}
            <input {id} type="text" value={String(current(m.name, s))} onchange={(e) => set(m.name, s, e.currentTarget.value)} />
          {:else}
            <input
              {id}
              type="number"
              min={s.min}
              max={s.max}
              step={s.type === "int" ? 1 : "any"}
              placeholder="default"
              value={current(m.name, s) as number | ""}
              onchange={(e) => set(m.name, s, e.currentTarget.value)}
            />
          {/if}
          {#if s.help}<p class="help">{s.help}</p>{/if}
        {/each}
      </div>
    </details>
  {/if}
{/each}

{#if gaps.length}
  <div class="warning" role="status">
    <p>A job with these settings cannot run:</p>
    <ul>
      {#each gaps as gap}<li><strong>{gap.title}:</strong> {gap.why}</li>{/each}
    </ul>
    <button type="button" onclick={chooseModels}>Choose models</button>
  </div>
{/if}

<style>
  .about {
    margin: 0;
    padding: 0 0.75rem 0.5rem;
    font-size: 0.82rem;
  }
  .warning {
    margin-top: 0.5rem;
    padding: 0.6rem 0.75rem;
    border: 1px solid var(--gold);
    border-radius: var(--radius);
    font-size: 0.82rem;
  }
  .warning ul {
    margin: 0 0 0.5rem;
    padding-left: 1.1rem;
  }
  .warning p {
    margin: 0 0 0.5rem;
  }
  .warning p:last-child {
    margin-bottom: 0;
  }
  .stage {
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: var(--panel);
  }
  .stage + :global(.stage) {
    margin-top: 0.5rem;
  }
  summary {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.55rem 0.75rem;
    cursor: pointer;
    font-weight: 600;
  }
  .badge {
    font-size: 0.72rem;
    font-weight: 500;
    padding: 0.05rem 0.45rem;
    border-radius: 999px;
    background: var(--accent-soft);
    color: var(--accent);
  }
  .grid {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 8.5rem;
    gap: 0.45rem 0.75rem;
    align-items: center;
    padding: 0.25rem 0.75rem 0.75rem;
  }
  .grid input[type="checkbox"] {
    justify-self: start;
  }
  .help {
    grid-column: 1 / -1;
    margin: -0.25rem 0 0.3rem;
    white-space: pre-line;
    font-size: 0.78rem;
    color: var(--muted);
  }
</style>
