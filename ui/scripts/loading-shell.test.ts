// The loading shell in index.html paints before the bundle arrives, so it
// repeats Carbon's colours and the theme script main.ts used to hold. These
// tests keep the copy from drifting.
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createContext, runInContext } from 'node:vm'
import { beforeEach, describe, expect, it } from 'vitest'

const UI = join(dirname(fileURLToPath(import.meta.url)), '..')
const read = (p: string) => readFileSync(join(UI, p), 'utf8')
const html = read('index.html')
const css = read('node_modules/carbon-components-svelte/css/all.css')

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

it("the shell's colours are Carbon's, in both themes", () => {
  const style = inline('style')
  const names = {
    '--bg': '--cds-background',
    '--ink': '--cds-text-primary',
    '--muted': '--cds-text-secondary',
  }
  for (const [shell, carbon] of [
    [/:root\s*$/, /:root\b(?!\[)/],
    [/:root\[theme='system'\]/, /:root\[theme=system\]/],
    [/:root\[theme='g100'\]/, /:root\[theme=g100\]/],
  ])
    for (const [ours, theirs] of Object.entries(names))
      expect(valueIn(style, shell, ours), `${shell} ${ours}`).toBe(
        valueIn(css, carbon, theirs),
      )
})

describe('the theme script', () => {
  const script = inline('script')
  const run = (storage: unknown) => {
    new Function('localStorage', script)(storage)
  }
  beforeEach(() => {
    document.documentElement.setAttribute('theme', 'system')
  })

  it('applies a stored choice', () => {
    for (const [choice, carbon] of [
      ['light', 'white'],
      ['dark', 'g100'],
    ]) {
      document.documentElement.setAttribute('theme', 'system')
      run({ getItem: () => choice })
      expect(document.documentElement.getAttribute('theme')).toBe(carbon)
    }
  })

  it('ignores anything else', () => {
    for (const value of [null, '', 'system', 'blue']) {
      run({ getItem: () => value })
      expect(document.documentElement.getAttribute('theme')).toBe('system')
    }
  })

  it('survives storage that throws', () => {
    expect(() =>
      run({
        getItem: () => {
          throw new Error('blocked')
        },
      }),
    ).not.toThrow()
    expect(document.documentElement.getAttribute('theme')).toBe('system')
  })

  it('the theme script leaks no global', () => {
    // a script's top-level `var` is a global of the context it runs in
    const context = createContext({
      localStorage: { getItem: () => 'dark' },
      document: { documentElement: { setAttribute: () => {} } },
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
