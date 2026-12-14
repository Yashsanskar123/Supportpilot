import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the API runs on :8000; the proxy avoids CORS entirely.
// For a separately hosted API set VITE_API_BASE_URL at build time (and add the origin to CORS_ORIGINS).
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": "http://localhost:8000", "/health": "http://localhost:8000" },
  },
});
