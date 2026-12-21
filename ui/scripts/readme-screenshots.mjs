// Captures the README's and guides' web UI screenshots from a running
// server that has real work in it - the e2e fixture's one-pixel outputs make
// a poor gallery. Read-only: it only navigates, it never queues a job.
//
//   DW_URL=http://gpu-box:8765 DW_API_TOKEN=... node scripts/readme-screenshots.mjs
//
// DW_SHOT_WORKSPACE, DW_SHOT_WORKFLOW and DW_SHOT_JOB pick what is shown;
// DW_SHOT_KEEP is a comma list of the workspaces left in the sidebar (the
// rest - test and probe workspaces - are hidden from the picture only).
// DW_SHOT_FILES is a comma list of the gallery files to compare (the second
// is the one opened in the detail panel), DW_SHOT_PROMPT the stored prompt.
// DW_SHOT_CHANNEL=chrome uses the installed Chrome, not Playwright's build.
// Shots land as PNG in DW_SHOT_OUT (default: a temp dir) for review before
// they are converted and copied into docs/img/.
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { chromium } from '@playwright/test'

const base = process.env.DW_URL ?? 'http://127.0.0.1:8765'
const token = process.env.DW_API_TOKEN ?? ''
const ws = process.env.DW_SHOT_WORKSPACE ?? 'shedding-skin-quartet'
const workflow = process.env.DW_SHOT_WORKFLOW ?? 'tool-musical-trailer'
// The job shot is there for its flow graph, so it defaults to a job whose
// workflow has one worth showing, in a workspace of its own
const jobWs = process.env.DW_SHOT_JOB_WORKSPACE ?? 'acorn-wars'
const job = process.env.DW_SHOT_JOB ?? '8e31d14dd7b1'
const keep = (process.env.DW_SHOT_KEEP ?? `default,${ws},${jobWs}`).split(',')
const poster =
  'BroadwayShowPoster/20260919-165014-18770998/final/BroadwayShowPoster-poster.0-0'
const files = (
  process.env.DW_SHOT_FILES ??
  [0, 2, 1, 3].map((n) => `${poster}.${n}.png`).join(',')
).split(',')
const prompt = process.env.DW_SHOT_PROMPT ?? 'acorn-wars/shot-03-the-turn'
const out = process.env.DW_SHOT_OUT ?? mkdtempSync(join(tmpdir(), 'dw-shots-'))

// [file, hash route, color schemes, options]. `view` is the editor view to
// click; `flow` scales the data-flow graph to its card instead of scrolling,
// and crops the picture just below it; `panel` pictures only the panel under
// that heading, `pick` first choosing the option that matches in its select.
const shots = [
  ['ui-overview', `ws/${ws}/overview`, ['light', 'dark']],
  ['ui-workflow', `ws/${ws}/workflows/${workflow}`, ['light']],
  ['ui-job', `ws/${jobWs}/jobs/${job}`, ['light'], { flow: true }],
  ['ui-gallery', `ws/${ws}/gallery`, ['light', 'dark']],
  ['ui-editor', `ws/${ws}/edit/${workflow}`, ['light'], { view: 'split' }],
  ['ui-models', 'server/models/downloaded', ['light']],
  [
    'ui-gallery-detail',
    `ws/${ws}/gallery?open=${encodeURIComponent(files[1] ?? files[0])}`,
    ['light'],
  ],
  [
    'ui-compare',
    `ws/${ws}/compare/${files.map(encodeURIComponent).join('/')}`,
    ['light'],
  ],
  ['ui-examples', 'shared/examples?shape=image', ['light']],
  [
    'ui-prompt-editor',
    `shared/prompt-edit/${encodeURIComponent(prompt)}`,
    ['light'],
  ],
  ['ui-status', `server/activity?ws=${jobWs}`, ['dark']],
  [
    'ui-connect',
    'server/connect',
    ['light', 'dark'],
    { panel: 'Connect from another machine', pick: /\(lan0\)/ },
  ],
  ['ui-caches', 'server/system', ['light', 'dark'], { panel: 'Caches' }],
]

const browser = await chromium.launch({
  channel: process.env.DW_SHOT_CHANNEL,
})
for (const [name, route, schemes, { view, flow, panel, pick } = {}] of shots) {
  for (const colorScheme of schemes) {
    const context = await browser.newContext({
      viewport: { width: 1440, height: flow ? 2400 : 900 },
      deviceScaleFactor: 2,
      colorScheme,
    })
    const page = await context.newPage()
    const login = token ? `?token=${encodeURIComponent(token)}` : ''
    await page.goto(`${base}/${login}#/${route}`)
    await page.waitForLoadState('networkidle').catch(() => {})
    await page.waitForTimeout(3000)
    // The first-run card is dismissed in this throwaway browser only
    const gotIt = page.getByRole('button', { name: 'Got it' })
    if (await gotIt.isVisible()) await gotIt.click()
    if (view) {
      await page
        .getByRole('button', { name: view, exact: true })
        .first()
        .click()
      await page.waitForTimeout(2500)
    }
    await page.evaluate((keep) => {
      for (const el of document.querySelectorAll('.wsgroup, .hiddentoggle'))
        el.style.display = 'none'
      for (const el of document.querySelectorAll('.ws.shut')) {
        const label = el.querySelector('.name')?.textContent?.trim()
        if (!keep.includes(label)) el.style.display = 'none'
      }
    }, keep)
    let clip
    if (flow) {
      // Warnings are part of this picture, and may be folded
      await page.evaluate(() => {
        for (const el of document.querySelectorAll('main details'))
          if (/note/.test(el.querySelector('summary')?.textContent ?? ''))
            el.open = true
      })
      clip = await page.evaluate(() => {
        const area = document.querySelector('.scrollarea')
        const svg = area.querySelector('svg')
        area.style.width = '100%'
        svg.style.width = '100%'
        svg.style.height = 'auto'
        return {
          x: 0,
          y: 0,
          width: 1440,
          height: area.getBoundingClientRect().bottom + 24,
        }
      })
    }
    const file = join(
      out,
      `${name}${colorScheme === 'dark' ? '-dark' : ''}.png`,
    )
    const target = panel
      ? page
          .locator('.panel')
          .filter({ has: page.getByRole('heading', { name: panel }) })
      : page
    if (pick) {
      const select = target.locator('select')
      const labels = await select.locator('option').allTextContents()
      const label = labels.find((text) => pick.test(text))
      if (label) await select.selectOption({ label: label.trim() })
    }
    await target.screenshot({ path: file, ...(clip && { clip }) })
    console.log(file)
    await context.close()
  }
}
await browser.close()
