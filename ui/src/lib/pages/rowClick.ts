// A click anywhere on a table row opens the row's own link (its first), with
// the modifier keys held, so a new tab works from the whole row. A control in
// the row, and a drag that selected text, keep the click to themselves. Set
// on a TableBody; the link is what the keyboard and a screen reader use.
export function rowClick(event: MouseEvent) {
  const at = event.target as Element
  if (at.closest('a, button, input, select')) return
  if (getSelection()?.toString()) return
  const { ctrlKey, metaKey, shiftKey } = event
  at.closest('tr')
    ?.querySelector('a')
    ?.dispatchEvent(
      new MouseEvent('click', {
        bubbles: true,
        cancelable: true,
        ctrlKey,
        metaKey,
        shiftKey,
      }),
    )
}
