<script lang="ts">
  // One moment of a video, as a still picture. `length` tells how long the video is, once that is known.
  let { src, at = 0, length = $bindable(0) }: { src: File | string; at?: number; length?: number } = $props();

  // The address and what it is change together, or a GIF would for a moment be read as the video before it.
  let shown = $state.raw<{ url: string; gif: boolean } | null>(null);
  let failed = $state(false);
  let video = $state<HTMLVideoElement>();

  $effect(() => {
    failed = false;
    length = 0;
    const gif = /\.gif$/i.test(typeof src === "string" ? src : src.name);
    if (typeof src === "string") return void (shown = { url: src, gif });
    const made = URL.createObjectURL(src);
    shown = { url: made, gif };
    return () => URL.revokeObjectURL(made);
  });
  $effect(() => {
    // Some browsers draw nothing before the first jump, so it is never quite to 0.
    if (video && length) video.currentTime = Math.min(Math.max(at, 0.001), length);
  });

  /** Drawn once, a GIF stands still. */
  function still(canvas: HTMLCanvasElement, from: string) {
    const image = new Image();
    image.onload = () => {
      [canvas.width, canvas.height] = [image.naturalWidth, image.naturalHeight];
      canvas.getContext("2d")?.drawImage(image, 0, 0);
    };
    image.onerror = () => canvas.isConnected && (failed = true);
    image.src = from;
  }
</script>

{#if failed}
  <p>This browser cannot show the video. It may still work: Selenarie reads more kinds.</p>
{:else if shown}
  {#key shown}
    {#if shown.gif}
      <canvas use:still={shown.url}></canvas>
    {:else}
      <!-- A video without a known length can still be shown from its start. -->
      <video bind:this={video} src={shown.url} muted playsinline preload="auto" onloadedmetadata={(e) => (length = Number.isFinite(e.currentTarget.duration) ? e.currentTarget.duration : 0)} onerror={(e) => e.currentTarget.isConnected && (failed = true)}></video>
    {/if}
  {/key}
{/if}

<style>
  canvas,
  video {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: contain;
  }
  p {
    margin: 0;
    padding: 1rem;
    font-size: 0.82rem;
    color: var(--muted);
  }
</style>
