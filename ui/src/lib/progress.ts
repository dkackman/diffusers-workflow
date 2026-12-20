import { formatBytes } from './format'
import type { JobEvent } from './types'

/** What a phase event means in the UI. The engine's vocabulary is small on
 * purpose - a phase says what the run is waiting on, not what any library
 * is doing internally. */
const PHASE_LABELS: Record<string, string> = {
  loading: 'loading',
  cached: 'models cached',
  generating: 'generating',
  decoding: 'decoding',
  saving: 'saving',
  task: 'running',
}

export interface StepProgress {
  /** The step's latest phase, or null before it reports one. */
  phase: string | null
  /** Ready-to-render text for that phase, detail included. */
  label: string | null
  /** The latest denoise counter, or null when the step has none yet. */
  denoise: { step: number; total_steps: number | null } | null
}

/** The progress of the step currently running.
 *
 * Everything here is scoped to the events since the last step_start:
 * a denoise counter belongs to the loop that emitted it, and carrying the
 * previous step's last one forward renders a full bar over a step that has
 * not started generating yet. */
export function stepProgress(events: JobEvent[]): StepProgress {
  let start = -1
  for (let i = events.length - 1; i >= 0; i--) {
    if (events[i].event === 'step_start') {
      start = i
      break
    }
  }

  let phase: JobEvent | null = null
  let denoise: JobEvent | null = null
  // A download the current phase is waiting on: only one newer than that
  // phase counts, so the next phase (loading ending) replaces it
  let download: JobEvent | null = null
  for (let i = events.length - 1; i > start; i--) {
    const event = events[i]
    if (!phase && !download && event.event === 'download_progress')
      download = event
    if (!phase && event.event === 'phase') phase = event
    if (!denoise && event.event === 'pipeline_step') denoise = event
    if (phase && denoise) break
  }

  return {
    phase: (phase?.phase as string) ?? null,
    label: download
      ? downloadLabel(download)
      : phase
        ? phaseLabel(phase)
        : null,
    denoise: denoise
      ? {
          step: denoise.step as number,
          total_steps: (denoise.total_steps as number | null) ?? null,
        }
      : null,
  }
}

// Which events a newer one of a kind supersedes, in what stepProgress reads
const SUPERSEDES: Record<string, string[]> = {
  phase: ['phase', 'download_progress'],
  download_progress: ['download_progress'],
  pipeline_step: ['pipeline_step'],
}

/** `window` with `event` taken in: the few events stepProgress reads, so a
 * live run is read without holding or rescanning its whole stream. Its
 * stepProgress equals that of every event fed through it; an event that
 * changes nothing returns the same array. */
export function progressWindow(
  window: JobEvent[],
  event: JobEvent,
): JobEvent[] {
  if (event.event === 'step_start') return [event]
  const dropped = SUPERSEDES[event.event]
  if (!dropped) return window
  return [...window.filter((e) => !dropped.includes(e.event)), event]
}

/** "loading acme/model" - the detail is what makes a phase worth showing. */
export function phaseLabel(event: JobEvent): string {
  const phase = event.phase as string
  const label = PHASE_LABELS[phase] ?? phase
  const detail = event.detail as string | null | undefined
  return detail ? `${label} ${detail}` : label
}

/** "downloading acme/model: 4.00 GB, 38.0 MB/s" - or, once bytes stop,
 * "no bytes for 45s" in place of the rate, as the server's own
 * phase_detail says it (dw/download_watch.py: format_progress). */
export function downloadLabel(event: JobEvent): string {
  const repo = event.repo_id as string
  const downloaded = (event.downloaded_bytes as number | undefined) ?? 0
  const rate = event.bytes_per_second as number | undefined
  const flat = event.seconds_since_bytes_changed as number | undefined
  let text = `downloading ${repo}: ${formatBytes(downloaded)}`
  if (rate) text += `, ${formatBytes(rate)}/s`
  else if (flat) text += `, no bytes for ${Math.round(flat)}s`
  return text
}

/** Seconds left in the running denoise loop, at the pace of its last six
 * steps, or null until three steps have arrived or when it has no total.
 *
 * `stepTimes` are the arrival clocks (ms) of its pipeline_step events. */
export function estimateEta(
  stepTimes: number[],
  denoise: StepProgress['denoise'],
): number | null {
  if (!denoise?.total_steps || stepTimes.length < 3) return null
  const window = stepTimes.slice(-6)
  const perStep = (window[window.length - 1] - window[0]) / (window.length - 1)
  const remaining = denoise.total_steps - denoise.step
  if (remaining <= 0 || perStep <= 0) return null
  return Math.round((remaining * perStep) / 1000)
}

/** The arrival clocks after `event`: a denoise step is recorded at `now`,
 * and a new step, iteration or status starts them over - the gap since the
 * previous loop's last step includes a model load, and would inflate the
 * ETA. Any other event leaves them as they were. */
export function nextStepTimes(
  times: number[],
  event: JobEvent,
  now: number,
): number[] {
  if (event.event === 'pipeline_step') return [...times.slice(-6), now]
  if (
    event.event === 'step_start' ||
    event.event === 'iteration_start' ||
    event.event === 'job_status'
  )
    return []
  return times
}

/** Why a queued job has not started, told by the server's own prefix:
 * `waiting for host RAM` (a free card the host cannot back yet),
 * `queued behind` (every card is running a job) or `waiting for <card>
 * (pinned)` (the card the job is pinned to is running another, #2062).
 * No kind is exposed. */
export function holdKind(
  waitingFor: string | null | undefined,
): 'host_ram' | 'cards_busy' | 'card_busy' | 'other' | null {
  if (!waitingFor) return null
  if (waitingFor.startsWith('waiting for host RAM')) return 'host_ram'
  if (/^waiting for \S+ \(pinned\)/.test(waitingFor)) return 'card_busy'
  if (waitingFor.startsWith('queued behind')) return 'cards_busy'
  return 'other'
}

/** The server's hold text for a person: its `~9 GB` figures read `about 9
 * GB`. The server string stays as it is (MCP reads it); only the screen
 * changes. */
export const holdText = (waitingFor: string): string =>
  waitingFor.replace(/~(?=\d)/g, 'about ')

/** The latest phase_stall still standing: one with no event of another
 * kind after it, since the server sends no "stall cleared" event. Repeated
 * stalls climb, so the latest carries the longest silence. */
export function activeStall(
  events: JobEvent[],
): { phase: string; seconds: number } | null {
  for (let i = events.length - 1; i >= 0; i--) {
    const event = events[i]
    if (event.event === 'warning' && event.kind === 'phase_stall') {
      return {
        phase: event.phase as string,
        seconds: event.seconds_since_last_progress as number,
      }
    }
    return null
  }
  return null
}
