/// <reference types="vitest/config" />
import { svelte } from '@sveltejs/vite-plugin-svelte'
import { optimizeCss } from 'carbon-preprocess-svelte'
import { defineConfig, type Plugin } from 'vite'

// Carbon's stylesheet names its fonts on IBM's own server. dw may be offline,
// and never sends a browser elsewhere: the rules are dropped here and the
// same two families come from the bundle (src/main.ts)
const localFonts: Plugin = {
  name: 'dw-local-fonts',
  enforce: 'pre',
  transform(code, id) {
    if (!/carbon-components-svelte\/css\/.*\.css/.test(id)) return
    return { code: code.replace(/@font-face\s*\{[^}]*\}/g, ''), map: null }
  },
}

// Dev server proxies API and outputs to the dw server (python -m dw.serve)
export default defineConfig({
  plugins: [localFonts, svelte(), optimizeCss()],
  // Vite's 500 kB notice fires on Monaco's own chunk (~3.9 MB, loaded only
  // when the JSON editor opens). What a page loads is budgeted, and failed,
  // by e2e/performance.spec.ts instead - raised only with Don
  build: { chunkSizeWarningLimit: 4500 },
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8765',
      '/outputs': 'http://127.0.0.1:8765',
    },
  },
  // Svelte's server-side build (the default package resolution) has no
  // mount()/component lifecycle - @testing-library/svelte needs the
  // client build, which the 'browser' condition selects.
  resolve: {
    conditions: process.env.VITEST ? ['browser'] : undefined,
  },
  test: {
    exclude: ['e2e/**', 'node_modules/**'],
    environment: 'jsdom',
    setupFiles: ['./vitest.setup.ts'],
  },
})
