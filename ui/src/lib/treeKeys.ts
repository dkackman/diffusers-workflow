/** The arrow keys in the sidebar's workspace tree, as a file tree has them:
 * Up and Down go row to row, Home and End to the ends, Right opens a folder
 * and then steps into it, Left goes from a workspace to its folder and then
 * shuts it, F2 renames a folder. Tab still reaches every row, so the rows
 * stay the links and buttons they are. A folder's button carries its key as
 * `data-folder`, and the list under it as `data-kids`. */
import type { Attachment } from 'svelte/attachments'

const ROWS = 'a[href], button[aria-expanded]:not([aria-haspopup])'

export function treeKeys(folder: {
  toggle: (key: string, open: boolean) => void
  rename: (key: string) => void
}): Attachment<HTMLElement> {
  return (node) => {
    function onkeydown(e: KeyboardEvent) {
      const at = (e.target as Element).closest<HTMLElement>(ROWS)
      if (!at || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return
      const rows = [...node.querySelectorAll<HTMLElement>(ROWS)]
      const i = rows.indexOf(at)
      const key = at.dataset.folder
      const open = at.getAttribute('aria-expanded') === 'true'
      const parent = at.closest<HTMLElement>('[data-kids]')?.dataset.kids
      const act: Record<string, (() => void) | undefined> = {
        ArrowDown: () => rows[i + 1]?.focus(),
        ArrowUp: () => rows[i - 1]?.focus(),
        Home: () => rows[0].focus(),
        End: () => rows[rows.length - 1].focus(),
        ArrowRight:
          key === undefined
            ? undefined
            : () => (open ? rows[i + 1]?.focus() : folder.toggle(key, true)),
        ArrowLeft:
          key !== undefined && open
            ? () => folder.toggle(key, false)
            : parent !== undefined
              ? () => rows.find((r) => r.dataset.folder === parent)?.focus()
              : undefined,
        F2: key === undefined ? undefined : () => folder.rename(key),
      }
      const run = act[e.key]
      if (!run) return
      e.preventDefault()
      run()
    }
    node.addEventListener('keydown', onkeydown)
    return () => node.removeEventListener('keydown', onkeydown)
  }
}
