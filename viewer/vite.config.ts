import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server proxies API calls to the Python server (scripts/serve_viewer.py).
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const api = (globalThis as any).process?.env?.NBASIM_API ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": api } },
});
