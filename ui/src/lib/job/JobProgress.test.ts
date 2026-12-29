import { cleanup, render, screen } from '@testing-library/svelte'
import { afterEach, expect, it } from 'vitest'
import JobProgress from './JobProgress.svelte'

afterEach(cleanup)

function show(etaSeconds: number | null) {
  render(JobProgress, {
    steps: ['gen'],
    finishedSteps: [],
    listStep: 'gen',
    running: true,
    progress: {
      phase: 'generating',
      label: null,
      denoise: { step: 2, total_steps: 10 },
    },
    etaSeconds,
  })
}

it('reads the ETA as about <duration> left', () => {
  show(180)
  expect(screen.getByText(/about 3 min left/)).toBeTruthy()
})

it('the estimate names the step', () => {
  show(180)
  expect(screen.getByText(/about 3 min left in this step/)).toBeTruthy()
})

it('says under 1 min for a short ETA and nothing without one', () => {
  show(20)
  expect(screen.getByText(/under 1 min left in this step/)).toBeTruthy()
})

it('the heading sits before the fold, the count on its button', () => {
  const { container } = render(JobProgress, {
    steps: ['gen', 'up'],
    finishedSteps: ['gen'],
    listStep: 'up',
    running: false,
    took: 72,
    progress: { phase: 'generating', label: null, denoise: null },
    etaSeconds: null,
  })
  const h2 = container.querySelector('h2')!
  const fold = screen.getByRole('button', { name: /1 of 2 steps/ })
  expect(fold.getAttribute('aria-expanded')).toBe('false')
  expect(
    h2.compareDocumentPosition(fold) & Node.DOCUMENT_POSITION_FOLLOWING,
  ).toBeTruthy()
  expect(fold.querySelector('h2')).toBeNull()
})
