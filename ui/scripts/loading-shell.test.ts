// The loading shell in index.html paints before the bundle arrives, so it
// repeats app.css's colours and the theme script main.ts used to hold. These
// tests keep the copy from drifting.
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createContext, runInContext } from 'node:vm'
import { beforeEach, describe, expect, it } from 'vitest'

const UI = join(dirname(fileURLToPath(import.meta.url)), '..')
const read = (p: string) => readFileSync(join(UI, p), 'utf8')
const html = read('index.html')
const css = read('src/app.css')

const inline = (tag: 'style' | 'script'): string => {
  const m = html.match(
    new RegExp(`<${tag}(?![^>]*\\bsrc=)[^>]*>([\\s\\S]*?)</${tag}>`),
  )
  if (!m) throw new Error(`index.html has no inline <${tag}>`)
  return m[1]
}

/** The value `name` has in the last rule for `selector` in `source` */
const valueIn = (source: string, selector: RegExp, name: string) => {
  const rules = [...source.matchAll(/([^{}]+)\{([^{}]*)\}/g)].filter(
    ([, on, body]) => selector.test(on) && body.includes(`${name}:`),
  )
  if (!rules.length) throw new Error(`no rule for ${selector} with ${name}`)
  return rules
    .at(-1)![2]
    .match(new RegExp(`${name}:\\s*([^;]+)`))![1]
    .trim()
    .replace(/^#(.)(.)(.)$/, '#$1$1$2$2$3$3')
}

it("the shell's colours are app.css's, in both themes", () => {
  const style = inline('style')
  const names = {
    '--boot-bg': '--background',
    '--boot-ink': '--foreground',
    '--boot-muted': '--muted-foreground',
  }
  for (const [shell, app] of [
    [/:root\s*$/, /:root\s*$/],
    [/:root\.dark\s*$/, /\.dark\s*$/],
  ])
    for (const [ours, theirs] of Object.entries(names))
      expect(valueIn(style, shell, ours), `${shell} ${ours}`).toBe(
        valueIn(css, app, theirs),
      )
})

it('the shell names no custom property app.css uses', () => {
  const named = [...inline('style').matchAll(/(--[\w-]+)\s*:/g)].map(
    (m) => m[1],
  )
  expect(named).not.toEqual([])
  expect(named.filter((name) => css.includes(name + ':'))).toEqual([])
})

describe('the theme script', () => {
  const script = inline('script')
  const run = (storage: unknown, system: 'light' | 'dark' = 'light') => {
    new Function('localStorage', 'matchMedia', script)(storage, () => ({
      matches: system === 'dark',
    }))
  }
  const dark = () => document.documentElement.classList.contains('dark')
  beforeEach(() => document.documentElement.classList.remove('dark'))

  it('applies a stored choice, whatever the system says', () => {
    run({ getItem: () => 'dark' }, 'light')
    expect(dark()).toBe(true)
    run({ getItem: () => 'light' }, 'dark')
    expect(dark()).toBe(false)
  })

  it('follows the system for anything else', () => {
    for (const value of [null, '', 'system', 'blue']) {
      run({ getItem: () => value }, 'dark')
      expect(dark()).toBe(true)
      run({ getItem: () => value }, 'light')
      expect(dark()).toBe(false)
    }
  })

  it('survives storage that throws', () => {
    const blocked = {
      getItem: () => {
        throw new Error('blocked')
      },
    }
    expect(() => run(blocked, 'dark')).not.toThrow()
    expect(dark()).toBe(true)
  })

  it('the theme script leaks no global', () => {
    // a script's top-level `var` is a global of the context it runs in
    const context = createContext({
      localStorage: { getItem: () => 'dark' },
      matchMedia: () => ({ matches: false }),
      document: { documentElement: { classList: { toggle: () => {} } } },
    })
    const before = Object.keys(context)
    runInContext(script, context)
    expect(Object.keys(context)).toEqual(before)
  })

  it('reads the key theme.ts writes', () => {
    expect(script).toContain("'dw-theme'")
    expect(read('src/lib/theme.ts')).toContain(
      "localStorage.setItem('dw-theme'",
    )
  })
})

describe('the shell text', () => {
  it('says the app did not load after 10 s', () => {
    const style = inline('style')
    expect(
      html.replace(/\s+/g, ' ').replace(/ ?<\/?span[^>]*> ?/g, ''),
    ).toContain(
      "dw didn't load. Reload the page; if that doesn't help, check that the server is running.",
    )
    expect(html).toContain('>Loading dw…<')
    expect(style).toMatch(/#boot \.failed \{[^}]*animation:[^;}]*\b10s\b/)
    expect(style).toMatch(/#boot \.loading \{[^}]*animation:[^;}]*\b10s\b/)
  })

  it('with no script the shell says so', () => {
    const page = new DOMParser().parseFromString(html, 'text/html')
    const text = [...page.querySelectorAll('noscript')]
      .map((n) => n.innerHTML.replace(/\s+/g, ' '))
      .join(' ')
    expect(text).toContain(
      'dw needs JavaScript. Turn it on for this page and reload.',
    )
    expect(text).toMatch(/#boot \.loading, #boot \.failed \{ display: none; \}/)
    expect(inline('style')).toMatch(/min-height: 100vh;\s*min-height: 100dvh;/)
  })

  it('main clears the shell before mounting', () => {
    const main = read('src/main.ts')
    expect(main.indexOf('replaceChildren')).toBeGreaterThan(-1)
    expect(main.indexOf('replaceChildren')).toBeLessThan(
      main.indexOf('mount(App'),
    )
    expect(main).not.toContain('dw-theme')
  })
})
