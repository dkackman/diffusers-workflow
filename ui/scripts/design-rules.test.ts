// @vitest-environment node
// What a component's own CSS may do beside the kit's, held mechanically
// (ui/CLAUDE.md; app.css's header says what each colour means)
import { readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { expect, it } from 'vitest'
import { sourceFiles } from './arch-metrics.mjs'

const UI = join(dirname(fileURLToPath(import.meta.url)), '..')

const APP = readFileSync(join(UI, 'src/app.css'), 'utf8')

// The places the running colour may appear: its Tailwind name (app.css), a
// running row and the bar a
// changed tile or card shows (frames.css), the job page's current step, the
// flow view's active step and segment and its legend's key to them, a model
// download in flight, and a request's progress. Everything else that runs is
// coloured by a variant of the kit's (`text-running`)
const LIVE_FILES = [
  'src/app.css',
  'src/frames.css',
  'src/lib/editor/FlowLegend.svelte',
  'src/lib/editor/FlowSegments.svelte',
  'src/lib/editor/FlowView.svelte',
  'src/lib/request/RequestProgress.svelte',
]

it('uses the running colour only where machine state is shown', () => {
  const using = sourceFiles()
    .filter((f) => styleOf(f).includes('var(--running)'))
    .map((f) => f.slice(UI.length + 1).replaceAll('\\', '/'))
  expect(using).toEqual(LIVE_FILES)
})

// The kit draws its own parts. A page that reached into one would keep a
// second look for it; what a part needs is set once, as a variant of it or in
// src/lib/ui
it('no page or feature restyles what the kit draws', () => {
  const reaching = sourceFiles()
    .filter((f) => f.endsWith('.svelte') && /data-slot/.test(styleOf(f)))
    .map((f) => f.slice(UI.length + 1).replaceAll('\\', '/'))
    .filter((f) => /^src\/lib\/(?!ui\/)[^/]+\//.test(f))
  expect(reaching).toEqual([])
})

it('no style names a colour that is not a token', () => {
  const LITERAL = /#[0-9a-f]{3,8}\b|\b(?:rgb|hsl|oklch)a?\(/i
  // app.css is where the tokens get theirs
  const literal = sourceFiles()
    .filter((f) => !f.endsWith('app.css'))
    .filter((f) => LITERAL.test(styleOf(f).replace(/\/\*[\s\S]*?\*\//g, '')))
    .map((f) => f.slice(UI.length + 1).replaceAll('\\', '/'))
  expect(literal).toEqual([])
})

// A replace that skips the router would skip its leave guards and its
// history stamp; everything else calls replaceRoute
it('location.replace appears only in the router', () => {
  const using = sourceFiles()
    .filter((f) => readFileSync(f, 'utf8').includes('location.replace('))
    .map((f) => f.slice(UI.length + 1).replaceAll('\\', '/'))
  expect(using).toEqual(['src/lib/router.svelte.ts'])
})

// What stands in for a picture is one map: `kindGlyph` in src/lib/media.ts.
// A second spelling of a glyph is a second map to keep in step
it('the kind glyphs are spelled only in media.ts', () => {
  const using = sourceFiles()
    .filter((f) => /[♪¶]/.test(readFileSync(f, 'utf8')))
    .map((f) => f.slice(UI.length + 1).replaceAll('\\', '/'))
  expect(using).toEqual(['src/lib/media.ts'])
})

// The CSS a file declares: a .svelte file's <style> blocks, or a .css file whole
function styleOf(file: string): string {
  const text = readFileSync(file, 'utf8')
  if (file.endsWith('.css')) return text
  if (!file.endsWith('.svelte')) return ''
  return [...text.matchAll(/<style[^>]*>([\s\S]*?)<\/style>/g)]
    .map((m) => m[1])
    .join('\n')
}

// A var(--x) that names nothing silently falls back (or to nothing). A
// custom property is defined for every file by a `:root` rule; for one file
// by its own `--x:` or `style:--x`, or by a component that imports it (the
// parent's value is inherited). A knob with a fallback, `var(--x, 1rem)`, is
// defined when any file sets it. A templated name (`var(--tone-${t})`) is
// not a name and is skipped. Tailwind writes the `@theme` ones to `:root`
const TOKEN = /(?<![\w-])(--[a-zA-Z0-9_-]+)\s*:/g
const tokensIn = (text: string) => [...text.matchAll(TOKEN)].map((m) => m[1])

/** The relative modules a file imports, as absolute paths */
const importsOf = (file: string, text: string) =>
  [...text.matchAll(/from\s+['"](\.[^'"]+)['"]/g)].map((m) =>
    resolve(dirname(file), m[1]),
  )

/** Each `file: --x` that names no custom property defined for it */
function undefinedTokens(sources: [string, string][]): string[] {
  const root = new Set<string>(
    [...APP.matchAll(/@theme[^{]*\{([^{}]*)\}/g)].flatMap(([, body]) =>
      tokensIn(body),
    ),
  )
  const anywhere = new Set<string>()
  const own = new Map<string, Set<string>>()
  for (const [file, text] of sources) {
    for (const block of text.matchAll(/:root\b[^{}]*\{([^{}]*)\}/g))
      for (const name of tokensIn(block[1])) root.add(name)
    const mine = new Set(tokensIn(text))
    for (const m of text.matchAll(/style:(--[a-zA-Z0-9_-]+)/g)) mine.add(m[1])
    own.set(file, mine)
    for (const name of mine) anywhere.add(name)
  }
  const parents = new Map<string, string[]>()
  for (const [file, text] of sources)
    for (const child of importsOf(file, text))
      parents.set(child, [...(parents.get(child) ?? []), file])
  const definedFor = (file: string, name: string, fallback: boolean) =>
    root.has(name) ||
    own.get(file)?.has(name) ||
    (parents.get(file) ?? []).some((p) => own.get(p)?.has(name)) ||
    (fallback && anywhere.has(name))
  const found: string[] = []
  for (const [file, text] of sources)
    for (const m of text.matchAll(/var\(\s*(--[a-zA-Z0-9_-]+)([$]?)\s*(,?)/g)) {
      const [, name, templated, fallback] = m
      if (templated) continue
      if (!definedFor(file, name, fallback === ','))
        found.push(`${file}: ${name}`)
    }
  return found
}

it('every var(--x) names a defined custom property', () => {
  const sources = sourceFiles().map((f): [string, string] => [
    f,
    readFileSync(f, 'utf8'),
  ])
  const found = undefinedTokens(sources).map((u) => u.slice(UI.length + 1))
  expect(found).toEqual([])
})

it('a custom property is defined by :root, its own file or its parent', () => {
  const at = (name: string) => join(UI, 'probe', name)
  const found = undefinedTokens([
    [at('app.css'), ':root {\n  --bg: #fff;\n}\n.x { --stray: 1px }\n'],
    [
      at('Parent.svelte'),
      "<script>import Child from './Child.svelte'</script>\n<style>.p { --gap: 2px }</style>",
    ],
    [
      at('Child.svelte'),
      '<style>.c { margin: var(--gap); color: var(--bg); padding: var(--stray); }</style>',
    ],
    [
      at('Other.svelte'),
      // --gap is not this file's parent's; a fallback knob set somewhere is
      // fine, a templated name is skipped
      '<style>.o { margin: var(--gap); width: var(--stray, 1px); color: var(--tone-${t}); }</style>',
    ],
  ])
  expect(found).toEqual([
    `${at('Child.svelte')}: --stray`,
    `${at('Other.svelte')}: --gap`,
  ])
})

// Spacing is the --space-* scale (app.css). The literals off it that predate
// this rule are counted per file in spacing-baseline.json, which only goes
// down: a file absent from it has none. `em` is left out, since it follows
// the type it sits in, and so is a literal equal to a step
const SPACING =
  /(?<![\w-])(?:(?:padding|margin)(?:-[a-z-]+)?|(?:row-|column-)?gap)\s*:\s*([^;{}]+)/g

/** The --space-* steps a stylesheet defines, in rem */
const spacingSteps = (css: string) =>
  new Set([...css.matchAll(/--space-\d+:\s*([\d.]+)rem/g)].map((m) => +m[1]))

/** Each rem or px literal in a padding, margin or gap that is no step */
function offScale(css: string, steps: Set<number>): string[] {
  const code = css.replace(/\/\*[\s\S]*?\*\//g, '')
  return [...code.matchAll(SPACING)].flatMap(([, value]) =>
    [...value.matchAll(/(?<![\w.])(\d*\.?\d+)(rem|px)\b/g)]
      .filter(([, n, unit]) => +n !== 0 && !(unit === 'rem' && steps.has(+n)))
      .map(([literal]) => literal),
  )
}

it('no file gains a spacing literal off the --space-* scale', () => {
  const steps = spacingSteps(APP)
  expect(steps.size).toBeGreaterThan(0)
  const baseline: Record<string, number> = JSON.parse(
    readFileSync(join(UI, 'scripts/spacing-baseline.json'), 'utf8'),
  )
  const found = new Map(
    sourceFiles()
      .map((f): [string, string[]] => [
        f.slice(UI.length + 1).replaceAll('\\', '/'),
        offScale(styleOf(f), steps),
      ])
      .filter(([, literals]) => literals.length > 0),
  )
  const problems: string[] = []
  for (const file of new Set([...Object.keys(baseline), ...found.keys()])) {
    const literals = found.get(file) ?? []
    const allowed = baseline[file] ?? 0
    if (literals.length > allowed)
      problems.push(
        `${file}: ${literals.length} off-scale, ${allowed} allowed - use var(--space-*) (has ${literals.join(', ')})`,
      )
    else if (literals.length < allowed)
      problems.push(
        `${file}: down to ${literals.length} from ${allowed} - lower it in scripts/spacing-baseline.json`,
      )
  }
  expect(problems).toEqual([])
})

it('offScale() finds the literals that are no step', () => {
  const steps = spacingSteps(':root { --space-1: .25rem; --space-2: .5rem; }')
  const css = `
    .a { padding: 0.4rem var(--space-1) 0.5rem 0; }
    .b { margin-top: -3px; row-gap: calc(var(--space-2) + .1rem); }
    .c { gap: 0.4em; width: 0.4rem; --card-gap: 0.4rem; }
    /* .d { padding: 0.9rem; } */
  `
  expect(offScale(css, steps)).toEqual(['0.4rem', '3px', '.1rem'])
})
