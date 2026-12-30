import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  base: "./",
  plugins: [react()],
  build: {
    outDir: "../src/kane3d/web/studio_dist",
    emptyOutDir: true,
    sourcemap: false,
    chunkSizeWarningLimit: 900,
    rollupOptions: {
      output: {
        manualChunks: {
          three: ["three"],
          react: ["react", "react-dom"],
        },
      },
    },
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8502",
        changeOrigin: true,
        configure(proxy) {
          proxy.on("proxyReq", (out, incoming) => {
            // Forward only this dev server's own local page origin.
            const { origin, host } = incoming.headers;
            if (/^(localhost|127[.]0[.]0[.]1):[0-9]+$/.test(host) && origin === "http://" + host) {
              out.setHeader("origin", "http://127.0.0.1:8502");
            }
          });
        },
      },
    },
  },
});
