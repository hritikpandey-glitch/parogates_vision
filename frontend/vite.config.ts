import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` serves the UI on :5173 and forwards the API to the vision service on :8090.
// `npm run build` writes dist/, which the vision service itself serves at http://<device>:8090/.
export default defineConfig({
  plugins: [react()],
  server: { host: true, proxy: { "/ui/api": "http://127.0.0.1:8090", "/setup": "http://127.0.0.1:8090" } },
});
