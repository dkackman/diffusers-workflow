// What a tier's Download now started, kept past the card that pressed it.
// TierAnswer is rebuilt whenever the preference's editor opens and closes
// (PreferenceCard renders it only while the editor is shut), and a reload
// rebuilds the page: without this the rebuilt card forgot the downloads
// the server was still running and offered Download now again. Held per
// target in memory, so every card asking about one target gets the same
// answer object back, and in the tab's session storage, so a reload keeps
// it. Storage that is missing or full only means a reload forgets.

import type { PrefetchResult } from '../types'

const STORAGE_KEY = 'dw.prefetch'

let held: Map<string, PrefetchResult> | null = null

function load(): Map<string, PrefetchResult> {
  if (held) return held
  held = new Map()
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY)
    const parsed: unknown = raw ? JSON.parse(raw) : null
    if (parsed && typeof parsed === 'object')
      for (const [target, result] of Object.entries(parsed))
        if (Array.isArray((result as PrefetchResult)?.started))
          held.set(target, result as PrefetchResult)
  } catch {
    /* an unreadable entry is a forgotten one */
  }
  return held
}

function save(map: Map<string, PrefetchResult>): void {
  try {
    if (map.size === 0) sessionStorage.removeItem(STORAGE_KEY)
    else
      sessionStorage.setItem(
        STORAGE_KEY,
        JSON.stringify(Object.fromEntries(map)),
      )
  } catch {
    /* session only */
  }
}

/** The last prefetch answer for `target`, the same object on every call */
export function recallPrefetch(target: string): PrefetchResult | null {
  return load().get(target) ?? null
}

/** Keep `result` as `target`'s prefetch; null forgets it */
export function keepPrefetch(
  target: string,
  result: PrefetchResult | null,
): void {
  const map = load()
  if (result === null) {
    if (!map.delete(target)) return
  } else map.set(target, result)
  save(map)
}

/** For tests: drop what is held in memory, so the next read is storage's */
export function resetPrefetchMemory(): void {
  held = null
}
