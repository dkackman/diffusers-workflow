// What moved on the server: one shared read of a workspace's change
// counters (GET /api/workspaces/{name}/changes) per workspace, asked every
// CHANGES_POLL_MS while something watching it is on screen and the tab is
// visible (poll.ts pauses it while hidden and asks once on return). A view
// of server data that is not live state reloads from `watch` - never on a
// timer of its own (ui/CLAUDE.md), and only through a `resource`
// (resource.svelte.ts), as an ESLint rule holds. Modelled on the notes
// channel (request/listening.svelte.ts): counted holders, a reply overtaken
// by a later ask dropped, and a failed read keeps the counters it had, so
// the next good read catches up -
// and one with no counters to keep (the first read failed) reloads all.
//
// Which view keeps itself fresh how is the page table in freshness.test.ts.
import { api } from './api'
import { poll } from './poll'
import type { ChangeCounts, WorkspaceChanges } from './types'

export const CHANGES_POLL_MS = 5000

/** A kind of data a page lists, or `workspaces`: the server-wide counter
 * of workspace create, delete and note writes */
export type ChangeKind = keyof ChangeCounts | 'workspaces'

interface Watcher {
  kinds: readonly ChangeKind[]
  fn: () => void
}

const count = (snapshot: WorkspaceChanges, kind: ChangeKind) =>
  kind === 'workspaces' ? snapshot.workspaces : snapshot.kinds[kind]

export class ChangeFeed {
  #workspace: string
  // Not reactive: who listens is bookkeeping, never shown
  // eslint-disable-next-line svelte/prefer-svelte-reactivity
  #watchers = new Set<Watcher>()
  #stop: (() => void) | null = null
  #asked = 0
  // The counters as last read: what the next read is compared to. Kept
  // while nothing watches, so a page that comes back reloads once for what
  // moved meanwhile rather than missing it
  #seen: WorkspaceChanges | null = null
  // A read failed before any succeeded: a page may have loaded itself
  // before a write the first counters already include
  #missed = false

  constructor(workspace: string) {
    this.#workspace = workspace
  }

  get watching(): number {
    return this.#watchers.size
  }

  /** Call `fn` when any of `kinds` moves, or the epoch does (a server
   * restart, the workspace made again: everything changed). Holds the feed
   * until the returned function is called. Written to be returned from an
   * $effect */
  watch(kinds: readonly ChangeKind[], fn: () => void): () => void {
    const watcher: Watcher = { kinds, fn }
    this.#watchers.add(watcher)
    if (this.#stop === null)
      this.#stop = poll(() => this.refresh(), CHANGES_POLL_MS)
    let held = true
    return () => {
      if (!held) return
      held = false
      this.#watchers.delete(watcher)
      if (this.#watchers.size > 0 || this.#stop === null) return
      this.#stop()
      this.#stop = null
    }
  }

  /** Read the counters now and call the watchers of what moved. A reply
   * overtaken by a later read is dropped; a failed one changes no counters.
   * When reads failed before the first good one, that one calls every
   * watcher */
  async refresh(): Promise<void> {
    const asked = ++this.#asked
    let next: WorkspaceChanges
    try {
      next = await api.workspaceChanges(this.#workspace)
    } catch {
      this.#missed ||= this.#seen === null
      return
    }
    if (asked !== this.#asked) return
    const seen = this.#seen
    this.#seen = next
    // The first read is the baseline, as each page loaded itself already -
    // unless a read failed first: what was written meanwhile is in these
    // counters and maybe not in the page, so everything may have moved
    if (!seen && !this.#missed) return
    const everything = !seen || seen.epoch !== next.epoch
    for (const watcher of [...this.#watchers]) {
      const moved =
        everything ||
        watcher.kinds.some((kind) => count(next, kind) !== count(seen, kind))
      if (!moved) continue
      try {
        watcher.fn()
      } catch {
        // one watcher failing does not keep the news from the rest
      }
    }
  }
}

// Not reactive: a feed is made on first ask, and what it calls is the news
const feeds: Record<string, ChangeFeed> = {}

/** The shared change feed for `workspace` */
export function changes(workspace: string): ChangeFeed {
  return (feeds[workspace] ??= new ChangeFeed(workspace))
}
