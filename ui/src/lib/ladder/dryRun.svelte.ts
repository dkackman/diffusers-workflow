// The live dry run under the chain editor (#1762): 300 ms after the last
// change to a draft, ask the server what each tier would run on this host
// if the draft were saved (`POST /api/preferences/{key}/check`, full=false,
// so no Hub call). Nothing is written. Each change to the draft takes a
// sequence number, which its check carries; an answer for an earlier number
// is dropped, so a slow check never paints over a later draft - not even one
// still inside its 300 ms. A 422 is the draft's shape error, held
// as `refused` for the card to show and to hold Save on. Any other failure
// (5xx, network, 401) drops the last answer - it was an earlier draft's, and
// a chip it refused may be gone - and sets `failed`: Save falls back to the
// PUT, which checks the draft itself.
import { api } from '../api'
import { ApiError } from '../apiErrors'
import type { PreferenceCheck } from '../types'
import { sendable, type Ladder } from './ladderDraft'

/** The quiet after the last change before checking */
export const DRY_RUN_AFTER_MS = 300

export type DryRun = {
  /** The latest check's answer; null before one lands or for an empty draft */
  readonly answer: PreferenceCheck | null
  /** The current draft has no answer yet: true from the change, through
   * the quiet and the round trip. `answer` is an earlier draft's meanwhile */
  readonly checking: boolean
  /** The server's 422 for the draft's shape, as caught; null otherwise */
  readonly refused: unknown
  /** The latest check failed for a reason other than the draft (not a 422) */
  readonly failed: boolean
}

export function dryRun(
  key: () => string,
  draft: () => Ladder,
  knownBlocked: () => string[],
): DryRun {
  let answer = $state<PreferenceCheck | null>(null)
  let checking = $state(false)
  let refused = $state<unknown>(null)
  let failed = $state(false)
  // Not state: which draft's answer is still wanted
  let sent = 0

  async function check(
    seq: number,
    name: string,
    ladder: Ladder,
    blocked: string[],
  ) {
    try {
      const got = await api.checkPreference(name, {
        ladder,
        full: false,
        known_blocked: blocked,
      })
      if (seq !== sent) return
      answer = got
      refused = null
      failed = false
    } catch (e) {
      if (seq !== sent) return
      answer = null
      const shape = e instanceof ApiError && e.status === 422
      refused = shape ? e : null
      failed = !shape
    } finally {
      if (seq === sent) checking = false
    }
  }

  $effect(() => {
    const name = key()
    const ladder = sendable(draft())
    // read deeply: a move inside a tier is a change
    const body = JSON.parse(JSON.stringify(ladder)) as Ladder
    const blocked = [...knownBlocked()]
    if (!Object.keys(body).length) {
      // nothing to check, and no answer to an earlier draft still stands
      sent++
      answer = null
      refused = null
      failed = false
      checking = false
      return
    }
    // numbered now, not when sent: a check in flight is this draft's no more
    const seq = ++sent
    checking = true
    const timer = setTimeout(() => {
      void check(seq, name, body, blocked)
    }, DRY_RUN_AFTER_MS)
    return () => clearTimeout(timer)
  })

  return {
    get answer() {
      return answer
    },
    get checking() {
      return checking
    },
    get refused() {
      return refused
    },
    get failed() {
      return failed
    },
  }
}
