import { defineConfig } from "vite";

// dist/player.js, the viewer that stages/export_moving.py puts into the web page of a splat that moves.
// Built after the studio's own page, whose build empties dist/.
export default defineConfig({
  publicDir: false,
  build: { target: "es2022", emptyOutDir: false, chunkSizeWarningLimit: 3600, lib: { entry: "src/player.ts", formats: ["es"], fileName: () => "player.js" } },
});
