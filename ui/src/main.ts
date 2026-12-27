import { mount } from 'svelte'
// Carbon first, so dw's own rules win where they say more
import '@fontsource/ibm-plex-sans/latin-400.css'
import '@fontsource/ibm-plex-sans/latin-600.css'
import '@fontsource/ibm-plex-mono/latin-400.css'
import 'carbon-components-svelte/css/all.css'
import './app.css'
import './frames.css'
import './patterns.css'

import App from './App.svelte'
import { adoptTokenFromUrl } from './lib/token'

adoptTokenFromUrl()

const target = document.getElementById('app')!
target.replaceChildren()
const app = mount(App, { target })

export default app
