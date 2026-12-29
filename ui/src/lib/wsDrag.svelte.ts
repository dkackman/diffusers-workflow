/** Dragging a workspace in the sidebar's tree, by the browser's own drag and
 * drop. A row that can be dragged names its workspace in `data-drag`; what
 * takes a drop has an id in `data-drop`. Which ids take which workspace, and
 * what a drop does, are the tree's. */
import type { Attachment } from 'svelte/attachments'

export class WorkspaceDrag {
  /** The workspace being dragged */
  name = $state<string | null>(null)
  /** The `data-drop` under the pointer, when a drop there would do something */
  over = $state<string | null>(null)
  #tree: {
    takes: (name: string, id: string) => boolean
    drop: (name: string, id: string) => void
  }

  constructor(tree: {
    takes: (name: string, id: string) => boolean
    drop: (name: string, id: string) => void
  }) {
    this.#tree = tree
  }

  #end = () => {
    this.name = null
    this.over = null
  }

  #landing(e: DragEvent): string | null {
    const at = (e.target as Element).closest<HTMLElement>('[data-drop]')
    const id = at?.dataset.drop
    return this.name && id && this.#tree.takes(this.name, id) ? id : null
  }

  #start(e: DragEvent) {
    const row = (e.target as Element).closest<HTMLElement>('[data-drag]')
    const name = row?.dataset.drag
    if (!name || !e.dataTransfer) return
    e.dataTransfer.effectAllowed = 'all'
    // a link brings its own data; the open workspace's row has none, and
    // Firefox starts no drag without any
    if (!e.dataTransfer.types.length) e.dataTransfer.setData('text', name)
    // after the browser has taken the drag's picture: Chrome cancels a drag
    // whose page changes under it as it starts
    setTimeout(() => (this.name = name))
  }

  #move(e: DragEvent) {
    this.over = this.#landing(e)
    if (!this.over) return
    e.preventDefault()
    if (e.dataTransfer) e.dataTransfer.dropEffect = 'move'
  }

  #drop(e: DragEvent) {
    const id = this.#landing(e)
    const name = this.name
    this.#end()
    if (!id || !name) return
    e.preventDefault()
    this.#tree.drop(name, id)
  }

  attach: Attachment<HTMLElement> = (node) => {
    const stop = new AbortController()
    const on = (type: string, run: (e: DragEvent) => void) =>
      node.addEventListener(type, run as (e: Event) => void, {
        signal: stop.signal,
      })
    on('dragstart', (e) => this.#start(e))
    on('dragover', (e) => this.#move(e))
    on('dragleave', (e) => {
      if (!node.contains(e.relatedTarget as Node | null)) this.over = null
    })
    on('drop', (e) => this.#drop(e))
    on('dragend', this.#end)
    return () => stop.abort()
  }
}
