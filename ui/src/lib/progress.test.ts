import { describe, expect, it } from 'vitest'
import {
  activeStall,
  estimateEta,
  holdKind,
  holdText,
  nextStepTimes,
  phaseLabel,
  stepProgress,
} from './progress'
import type { JobEvent } from './types'

let seq = 0
const event = (name: string, fields: Record<string, unknown> = {}) =>
  ({ seq: seq++, event: name, ...fields }) as unknown as JobEvent

describe('stepProgress', () => {
  it('reports the latest phase of the running step', () => {
    const progress = stepProgress([
      event('step_start', { step: 'gen' }),
      event('phase', { phase: 'loading', detail: 'acme/model' }),
      event('phase', { phase: 'generating', detail: 'acme/model' }),
    ])
    expect(progress.phase).toBe('generating')
    expect(progress.label).toBe('generating acme/model')
  })

  it('drops the previous step’s denoise counter at a new step', () => {
    const progress = stepProgress([
      event('step_start', { step: 'one' }),
      event('pipeline_step', { step: 25, total_steps: 25 }),
      event('step_end', { step: 'one' }),
      event('step_start', { step: 'two' }),
      event('phase', { phase: 'loading', detail: 'other/model' }),
    ])
    // The bar would otherwise render 25/25 over a step that is still loading
    expect(progress.denoise).toBeNull()
    expect(progress.label).toBe('loading other/model')
  })

  it('keeps the counter of the step that is generating', () => {
    const progress = stepProgress([
      event('step_start', { step: 'gen' }),
      event('phase', { phase: 'generating' }),
      event('pipeline_step', { step: 3, total_steps: 25 }),
      event('pipeline_step', { step: 4, total_steps: 25 }),
    ])
    expect(progress.denoise).toEqual({ step: 4, total_steps: 25 })
  })

  it('shows a download the loading phase is waiting on', () => {
    const progress = stepProgress([
      event('step_start', { step: 'gen' }),
      event('phase', { phase: 'loading', detail: 'acme/model' }),
      event('download_progress', {
        repo_id: 'acme/model',
        downloaded_bytes: 3 * 1024 ** 3,
        bytes_per_second: 40 * 1024 ** 2,
      }),
      event('download_progress', {
        repo_id: 'acme/model',
        downloaded_bytes: 4 * 1024 ** 3,
        bytes_per_second: 38 * 1024 ** 2,
      }),
    ])
    // Still the loading phase - only the text says what it waits on
    expect(progress.phase).toBe('loading')
    expect(progress.label).toBe('downloading acme/model: 4.00 GB, 38.0 MB/s')
  })

  it('says how long a stalled download has been flat', () => {
    const progress = stepProgress([
      event('step_start', { step: 'gen' }),
      event('phase', { phase: 'loading', detail: 'acme/model' }),
      event('download_progress', {
        repo_id: 'acme/model',
        downloaded_bytes: 4 * 1024 ** 3,
        bytes_per_second: 0,
        seconds_since_bytes_changed: 45.2,
      }),
    ])
    expect(progress.label).toBe(
      'downloading acme/model: 4.00 GB, no bytes for 45s',
    )
  })

  it('drops the download once the next phase begins', () => {
    const progress = stepProgress([
      event('step_start', { step: 'gen' }),
      event('phase', { phase: 'loading', detail: 'acme/model' }),
      event('download_progress', {
        repo_id: 'acme/model',
        downloaded_bytes: 4 * 1024 ** 3,
        bytes_per_second: 38 * 1024 ** 2,
      }),
      event('phase', { phase: 'generating', detail: 'acme/model' }),
    ])
    expect(progress.label).toBe('generating acme/model')
  })

  it('reports nothing before the first step starts', () => {
    const progress = stepProgress([event('workflow_start', { steps: ['gen'] })])
    expect(progress).toEqual({ phase: null, label: null, denoise: null })
  })
})

describe('phaseLabel', () => {
  it('renders a detailless phase on its own', () => {
    expect(phaseLabel(event('phase', { phase: 'decoding' }))).toBe('decoding')
  })

  it('passes an unknown phase through rather than dropping it', () => {
    expect(phaseLabel(event('phase', { phase: 'uploading' }))).toBe('uploading')
  })
})

describe('estimateEta', () => {
  it('projects the remaining steps at the recent per-step pace', () => {
    // 1s per step, 6 of 10 done: 4 left
    expect(
      estimateEta([0, 1000, 2000, 3000], { step: 6, total_steps: 10 }),
    ).toBe(4)
  })

  it('reads only the last six arrivals, so a slow start fades out', () => {
    expect(
      estimateEta([0, 50000, 51000, 52000, 53000, 54000, 55000], {
        step: 7,
        total_steps: 9,
      }),
    ).toBe(2)
  })

  it('says nothing on fewer than three arrivals', () => {
    expect(estimateEta([0, 1000], { step: 2, total_steps: 10 })).toBeNull()
  })

  it('says nothing without a total, or with nothing left', () => {
    expect(estimateEta([0, 1, 2], { step: 3, total_steps: null })).toBeNull()
    expect(estimateEta([0, 1, 2], null)).toBeNull()
    expect(estimateEta([0, 1, 2], { step: 10, total_steps: 10 })).toBeNull()
  })
})

describe('nextStepTimes', () => {
  it('records a denoise step, keeping a window of seven', () => {
    const times = [1, 2, 3, 4, 5, 6, 7]
    expect(nextStepTimes(times, event('pipeline_step'), 8)).toEqual([
      2, 3, 4, 5, 6, 7, 8,
    ])
  })

  it('starts over at a new step, iteration or status change', () => {
    for (const name of ['step_start', 'iteration_start', 'job_status'])
      expect(nextStepTimes([1, 2, 3], event(name), 9)).toEqual([])
  })

  it('leaves the clocks alone on any other event', () => {
    const times = [1, 2, 3]
    expect(nextStepTimes(times, event('log'), 9)).toBe(times)
  })
})

describe('activeStall', () => {
  const stall = (seconds: number) =>
    event('warning', {
      kind: 'phase_stall',
      phase: 'loading',
      seconds_since_last_progress: seconds,
    })
  it('is the latest stall, so a repeat carries the higher seconds', () => {
    expect(
      activeStall([
        event('phase', { phase: 'loading' }),
        stall(60),
        stall(120),
      ]),
    ).toEqual({ phase: 'loading', seconds: 120 })
  })
  it('is cleared by a later event of another kind', () => {
    expect(
      activeStall([stall(60), event('phase', { phase: 'generating' })]),
    ).toBeNull()
  })
  it('is null with no stall', () => {
    expect(activeStall([event('phase', { phase: 'loading' })])).toBeNull()
    expect(activeStall([])).toBeNull()
  })
})

describe('holdKind', () => {
  it('tells the holds by prefix', () => {
    expect(holdKind('waiting for host RAM: needs ~9 GB')).toBe('host_ram')
    expect(holdKind('queued behind 2 running job(s) on every card')).toBe(
      'cards_busy',
    )
    expect(
      holdKind('waiting for cuda:0 (pinned): running job abc, 3 min in'),
    ).toBe('card_busy')
    expect(holdKind('waiting for cuda:1 (pinned): running job abc')).toBe(
      'card_busy',
    )
    expect(holdKind('something else')).toBe('other')
    expect(holdKind(null)).toBeNull()
  })
})

describe('holdText', () => {
  it('rewrites a tilde before a figure to about', () => {
    expect(holdText('waiting for host RAM: needs ~12 GB, ~8.5 GB free')).toBe(
      'waiting for host RAM: needs about 12 GB, about 8.5 GB free',
    )
  })
  it('leaves text without a tilde figure alone', () => {
    expect(holdText('queued behind 2 running job(s) on every card')).toBe(
      'queued behind 2 running job(s) on every card',
    )
  })
})
