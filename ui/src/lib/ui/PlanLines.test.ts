import { cleanup, render } from '@testing-library/svelte'
import { afterEach, expect, it } from 'vitest'
import PlanLines from './PlanLines.svelte'
import type { Plan } from '../types'

afterEach(cleanup)

const plan = {
  fingerprint: 'sha256:abc',
  steps: 2,
  list_entries: {},
  cached_steps: null,
  elided_steps: [],
  downloads_required: [
    { repo: 'org/m', gb: 4.2, gated: false, access_blocked: false },
  ],
  estimate: {
    minutes: 3,
    basis: 'catalog',
    device: 'cuda',
    measured_on: null,
    partial: false,
    unpriced: [],
    runs: null,
    cached_minutes: 3,
  },
  workspace: 'default',
} as Plan

it('shows the summary and keeps the lines behind What a job will do', () => {
  const { container } = render(PlanLines, { props: { plan } })
  expect(container.querySelector('p')?.textContent).toBe(
    'about 3 min · downloads 4.2 GB first',
  )
  const details = container.querySelector('details') as HTMLDetailsElement
  expect(details.open).toBe(false)
  expect(details.querySelector('summary')?.textContent).toBe(
    'What a job will do',
  )
  const lines = details.querySelector('pre')?.textContent ?? ''
  expect(lines).toContain('2 steps')
  expect(lines).toContain('needs download: org/m (4.2 GB)')
  expect(lines.split('\n').length).toBeGreaterThan(2)
})

it.each([true, false])(
  'styles an inherited figure as a warning only when low_confidence: %s',
  (low_confidence) => {
    const { container } = render(PlanLines, {
      props: {
        plan: {
          ...plan,
          downloads_required: [],
          estimate: {
            ...plan.estimate,
            basis: 'inherited',
            minutes: 2.5,
            inherited_from: 'templates/x',
            low_confidence,
          },
        } as Plan,
      },
    })
    const figure = [...container.querySelectorAll('pre span')].find((span) =>
      span.textContent?.includes('inherited from templates/x'),
    )!
    expect(figure.classList.contains('warn')).toBe(low_confidence)
    // still one line per plan line, so the copied and read text is unchanged
    expect(container.querySelector('pre')?.textContent).toBe(
      `2 steps\nabout 2.5 min, inherited from templates/x${low_confidence ? ', low confidence' : ''}`,
    )
  },
)

it('styles the download and withheld lines as warnings', () => {
  const { container } = render(PlanLines, {
    props: {
      plan: {
        ...plan,
        downloads_required: [
          { repo: 'org-a/gated', gb: 2, gated: true, access_blocked: true },
          { repo: 'org-b/missing', gb: 2, gated: false, not_found: true },
        ],
        estimate: {
          ...plan.estimate,
          basis: 'unknown',
          minutes: null,
          withheld: 'not priced from templates/x: sizes differ',
          inherited_from: 'templates/x',
        },
      } as Plan,
    },
  })
  const warned = [...container.querySelectorAll('pre span.warn')].map(
    (span) => span.textContent,
  )
  expect(warned).toEqual([
    'no figure - withheld (not priced from templates/x)',
    "needs download: org-a/gated (2 GB, gated: this box's token can't reach it), org-b/missing (2 GB, not found)",
  ])
})
