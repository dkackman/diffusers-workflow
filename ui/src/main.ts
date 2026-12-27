import { mount } from 'svelte'
// The fonts come from the bundle: dw may be offline, and never sends a
// browser elsewhere
import '@fontsource-variable/geist'
import '@fontsource-variable/geist-mono'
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
