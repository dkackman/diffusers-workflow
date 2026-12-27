// The theme choice: 'system' follows the OS, the other two are remembered in
// localStorage 'dw-theme'. Dark is the root's `dark` class; index.html sets it
// before the first paint, from the same key
export type Theme = 'system' | 'light' | 'dark'

const osDark = () => window.matchMedia('(prefers-color-scheme: dark)')

/** Draws the page in `theme` */
function show(theme: Theme): void {
  document.documentElement.classList.toggle(
    'dark',
    theme === 'dark' || (theme === 'system' && osDark().matches),
  )
}

/** Keeps a page that follows the system on it as the system changes; answers
 * how to stop */
export function followSystem(current: () => Theme): () => void {
  const os = osDark()
  const follow = () => show(current())
  os.addEventListener('change', follow)
  return () => os.removeEventListener('change', follow)
}

export function initialTheme(): Theme {
  try {
    const stored = localStorage.getItem('dw-theme')
    return stored === 'light' || stored === 'dark' ? stored : 'system'
  } catch {
    return 'system'
  }
}

/** What a press on the theme button switches to. */
export function nextTheme(t: Theme): Theme {
  return t === 'system' ? 'light' : t === 'light' ? 'dark' : 'system'
}

/** The theme button's name and title: where it is, and what a press does. */
export function themeLabel(t: Theme): string {
  return `Theme: ${t}. Switch to ${nextTheme(t)}.`
}

// Applies the next theme in the cycle and returns it
export function cycleTheme(current: Theme): Theme {
  const next = nextTheme(current)
  show(next)
  try {
    if (next === 'system') localStorage.removeItem('dw-theme')
    else localStorage.setItem('dw-theme', next)
  } catch {
    /* fine - applies for this session */
  }
  return next
}
