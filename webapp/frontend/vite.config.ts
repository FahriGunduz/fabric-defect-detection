import path from "node:path";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Production build is served by the FastAPI backend (webapp/backend/main.py).
// `npm run dev` proxies /api to the backend for development.
export default defineConfig({
  plugins: [react()],
  resolve: { alias: { "@": path.resolve(__dirname, "./src") } },
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8770" } },
  build: { outDir: "dist", chunkSizeWarningLimit: 1200 },
});
