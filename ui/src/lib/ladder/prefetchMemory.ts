// What a tier's Download now started, kept past the card that pressed it.
// TierAnswer is rebuilt whenever the preference's editor opens and closes
// (PreferenceCard renders it only while the editor is shut), and a reload
// rebuilds the page: without this the rebuilt card forgot the downloads
// the server was still running and offered Download now again. Held per
// `prefetchKey` in memory - the target, the tier and the arguments the
// ladder gives it, as a ladder may name one workflow on two tiers or with
// other arguments, and each asks for its own downloads (#1899) - so every
// card asking the same thing gets the same answer object back, and in the
// tab's session storage, so a reload keeps it. Storage that is missing or
// full only means a reload forgets, and so does an entry stored under
// anything but a key made here (a bare target name, before #1899).

import type { PrefetchResult } from '../types'

const STORAGE_KEY = 'dw.prefetch'

let held: Map<string, PrefetchResult> | null = null

/** `value` with every object's keys in sorted order, lists as they are */
function sorted(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sorted)
  if (!value || typeof value !== 'object') return value
  const from = value as Record<string, unknown>
  return Object.fromEntries(
    Object.keys(from)
      .sort()
      .map((key) => [key, sorted(from[key])]),
  )
}

/** What one prefetch is kept under: the target, the tier and its arguments,
 * whatever order they were written in. None and `{}` are the same */
export function prefetchKey(
  target: string,
  tier: string,
  targetArguments: Record<string, unknown> = {},
): string {
  return JSON.stringify([target, tier, sorted(targetArguments)])
}

function isKey(key: string): boolean {
  try {
    const parts: unknown = JSON.parse(key)
    return Array.isArray(parts) && parts.length === 3
  } catch {
    return false
  }
}

function load(): Map<string, PrefetchResult> {
  if (held) return held
  held = new Map()
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY)
    const parsed: unknown = raw ? JSON.parse(raw) : null
    if (parsed && typeof parsed === 'object')
      for (const [key, result] of Object.entries(parsed))
        if (isKey(key) && Array.isArray((result as PrefetchResult)?.started))
          held.set(key, result as PrefetchResult)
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

/** The last prefetch answer kept under `key` (a `prefetchKey`), the same
 * object on every call */
export function recallPrefetch(key: string): PrefetchResult | null {
  return load().get(key) ?? null
}

/** Keep `result` as the prefetch under `key`; null forgets it */
export function keepPrefetch(key: string, result: PrefetchResult | null): void {
  const map = load()
  if (result === null) {
    if (!map.delete(key)) return
  } else map.set(key, result)
  save(map)
}

/** For tests: drop what is held in memory, so the next read is storage's */
export function resetPrefetchMemory(): void {
  held = null
}
