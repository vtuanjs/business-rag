import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The app always calls the backend at an absolute URL (VITE_API_URL, see
// src/lib/config.js) rather than relying on this dev server as a proxy —
// so this file only needs to pick its own port. Backend runs separately
// (`just dev`/`just start`, on :3000) — see web/.env.development.
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "dist",
  },
  server: {
    port: 8000,
  },
});
