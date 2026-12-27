import { optimizeImports } from 'carbon-preprocess-svelte'
import { vitePreprocess } from '@sveltejs/vite-plugin-svelte'

/** @type {import("@sveltejs/vite-plugin-svelte").SvelteConfig} */
export default {
  // Carbon's components are imported from the package's root and rewritten to
  // their own files, so a page loads only the ones it uses
  preprocess: [vitePreprocess(), optimizeImports()],
  compilerOptions: {
    // Carbon's own events (a modal's `on:close`, a menu item's `on:click`)
    // have no callback prop, so `on:` on a component is not a mistake here.
    // `on:` on an element still warns. Its named slots are slots, too: the
    // ones its types leave out as props take `slot=`
    warningFilter: (warning) =>
      !warning.filename?.includes('node_modules') &&
      !(
        warning.code === 'event_directive_deprecated' &&
        warning.message.includes('component events')
      ) &&
      warning.code !== 'slot_attribute_deprecated' &&
      warning.code !== 'svelte_fragment_deprecated',
  },
}
