import type { NotificationQueue } from 'carbon-components-svelte'
import { describeError } from './apiErrors'
import { copyText } from './clipboard'

/** What to do about an action that failed because the server was out of
 * reach - unlike a load, nothing retries it */
export const OFFLINE_ACTION_REMEDY = 'Try again once the server is back.'

/** How long a success shows */
export const SUCCESS_MS = 4000
/** How long an undo toast offers to take the action back */
export const UNDO_MS = 8000
/** How long news with a place to go and see stays */
export const NEWS_MS = 12000

type Queue = Pick<NotificationQueue, 'add' | 'update' | 'remove'>
type Toast = Parameters<Queue['add']>[0]

// Carbon's queue, mounted once by App.svelte
let queue: Queue | null = null
export function useQueue(mounted: Queue | null): void {
  queue = mounted
}

// Carbon keeps a toast that has an action until it is pressed; dw's undo and
// news go on their own, so their time is kept here
const leaving = new Map<string, ReturnType<typeof setTimeout>>()
let made = 0

/** Shows a toast, in place of the one that has its id. `ms` 0 stays until
 * dismissed */
function show(toast: Toast, ms: number, id = `toast-${made++}`): string {
  clearTimeout(leaving.get(id))
  leaving.delete(id)
  const next = { lowContrast: true, action: undefined, subtitle: '', ...toast }
  if (!queue?.update(id, next)) queue?.add({ ...next, id })
  if (ms)
    leaving.set(
      id,
      setTimeout(() => notify.dismiss(id), ms),
    )
  return id
}

/** All app feedback goes through here, not Carbon's queue directly - one
 * place owns durations and dismissal semantics. Successes announce and
 * leave; errors stay until the user dismisses them. An id makes an error
 * replace its previous occurrence instead of stacking (a re-fired JSON
 * parse error on every blur, say). An undo is a success that can be taken
 * back from the toast for as long as it shows. */
export const notify = {
  success(message: string) {
    show({ kind: 'success', title: message }, SUCCESS_MS)
  },
  error(
    message: string,
    id?: string,
    action?: { label: string; onClick: () => void },
  ) {
    show({ kind: 'error', title: message, action }, 0, id)
  },
  /** A failed action: what was being done, why not, and what to do. The
   * full message is one click away for pasting into a report: Copy details
   * keeps the toast up (Carbon closes one whose action does not
   * prevent the default), and when the copy fails the detail moves into
   * the toast to be selected by hand. `more` is lines of the caller's put
   * after the error's own detail: which names a bulk action left behind. */
  failure(doing: string, e: unknown, id?: string, more?: string) {
    const described = describeError(e)
    const { title } = described
    const detail =
      [described.detail, more].filter(Boolean).join('\n') || undefined
    // A load reloads when the server is back; a failed action does not
    const remedy =
      described.kind === 'offline' ? OFFLINE_ACTION_REMEDY : described.remedy
    const say = (subtitle: string | undefined, at?: string): string => {
      const shown = show(
        {
          kind: 'error',
          title: `Couldn't ${doing}: ${title}`,
          subtitle,
          action:
            detail === undefined
              ? undefined
              : {
                  label: 'Copy details',
                  onClick: (event: MouseEvent) => {
                    event.preventDefault()
                    void copyText(detail).then((ok) =>
                      ok
                        ? notify.success('Copied')
                        : say(remedy ? `${remedy}\n${detail}` : detail, shown),
                    )
                  },
                },
        },
        0,
        at,
      )
      return shown
    }
    say(remedy, id)
  },
  /** `id` lets the caller take the toast away (`dismiss`) when the thing
   * it offers to undo turned out not to have happened */
  undo(message: string, onUndo: () => void, id?: string) {
    show(
      {
        kind: 'success',
        title: message,
        action: { label: 'Undo', onClick: onUndo },
      },
      UNDO_MS,
      id,
    )
  },
  /** Something that happened elsewhere, with the button that goes to it */
  news(message: string, action: { label: string; onClick: () => void }) {
    show({ kind: 'info', title: message, action }, NEWS_MS)
  },
  dismiss(id: string) {
    clearTimeout(leaving.get(id))
    leaving.delete(id)
    queue?.remove(id)
  },
}
