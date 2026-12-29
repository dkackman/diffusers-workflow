import { untrack } from 'svelte'

/** How many overlays are open. A page's own Escape handler (clearing a
 * selection, closing a detail) asks this first, so the Escape that closes
 * an overlay does not also act on the page beneath it. Each wrapper holds
 * a layer while it is open. */
let open = $state(0)
// The count itself is plain: state read in an effect's teardown is what it
// was before the change that ran it, and a count written from that is off
let layers = 0

// Called from a wrapper's $effect: the count is written without being read
// as a dependency, or the effect would rerun on its own write
export function holdLayer(): () => void {
  untrack(() => (open = layers += 1))
  let held = true
  return () => {
    if (held) {
      held = false
      untrack(() => (open = layers -= 1))
    }
  }
}

/** Whether more than `own` overlays are open: an overlay asking whether one
 * is open above itself (the media viewer) passes the layer it holds. */
export function overlayOpen(own = 0): boolean {
  return open > own
}

/** Where one overlay portals: an element of its own, put as the overlay opens
 * at the end of the full-screen element when one is showing (the browser draws
 * nothing outside it, so a dialog on <body> would be open and unseen), else of
 * <body>. So what opened last is on top, and it stays put while it closes. */
export function portalTarget(isOpen: () => boolean): {
  readonly to: HTMLElement
} {
  const to = document.createElement('div')
  document.body.append(to)
  $effect.pre(() => {
    if (isOpen()) (document.fullscreenElement ?? document.body).append(to)
  })
  $effect(() => () => to.remove())
  return { to }
}
