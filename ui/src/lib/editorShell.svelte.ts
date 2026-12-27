// What the workflow and prompt editors share about the document they edit:
// the document and the baseline its dirty flag compares against, the JSON
// view's draft, the view picked (remembered per editor), and where a save
// lands. Also whether the document loaded, the ETag it was read at and
// the preconditions a save sends from them, and the flushers a page's
// debounced inputs register so a save, a view switch or a leave sees every
// keystroke - with the field still focused inside `root`, whose change
// commits only on blur.
// Constructed during a page's component init, since it registers the
// JSON-mirror, tab-close and leave-guard effects there.
// `watchRemote` (also called at init) follows the server's copy: when the
// change feed moves the document's kind it reads the document again, and a
// newer ETag reloads an unedited document with a toast, or holds the read
// and sets `remote` 'diverged' for the page's banner (ui/RemoteChanged):
// Load theirs takes the held read, Keep mine leaves the ETag alone so the
// next save meets the `stale_write` question. A read that finds the file
// gone sets `remote` 'gone', and the next save creates it again. The flush
// a re-read makes is quiet: a broken JSON draft is held, never toasted. A
// read begun before a load or a save is not news, nor one at the ETag the
// user already declined.
// A move seen while `busy` is read again once it clears, and text still
// mid-IME-composition counts as an edit, so it is never loaded over.
// `remoteLoads` counts the loads the server's copy caused (a reload, Load
// theirs), so a page can drop what it said about the copy replaced - a
// validation verdict.
import { tick, untrack, type Component } from 'svelte'
import Json from 'carbon-icons-svelte/lib/Json.svelte'
import SplitScreen from 'carbon-icons-svelte/lib/SplitScreen.svelte'
import List from 'carbon-icons-svelte/lib/List.svelte'
import Flow from 'carbon-icons-svelte/lib/Flow.svelte'
import { overlayOpen } from './ui/layers.svelte'
import type { WritePreconditions } from './apiRequest'
import type { ChangeKind } from './changes.svelte'
import { confirmDialog } from './confirm.svelte'
import { isNameSegment } from './names'
import { addLeaveGuard } from './router.svelte'
import { describeError } from './apiErrors'
import { resource } from './resource.svelte'
import { notify } from './toast'
import type { UndoTarget } from './destructive'

export type EditorView = 'form' | 'split' | 'json' | 'flow'

/** Every view an editor can offer, with its words; an editor filters this
 * by the views it has (`DocumentEditor`'s `views`). */
export const EDITOR_VIEWS: {
  value: EditorView
  label: string
  title: string
  icon: Component<{ size?: number }>
}[] = [
  { value: 'form', label: 'form', title: 'edit with a form', icon: List },
  {
    value: 'split',
    label: 'split',
    title: 'form beside the JSON - both editable, blur applies',
    icon: SplitScreen,
  },
  {
    value: 'json',
    label: 'JSON',
    title: 'edit the raw JSON, schema-aware',
    icon: Json,
  },
  {
    value: 'flow',
    label: 'flow',
    title:
      'read-only data-flow diagram: steps as boxes, previous_result as edges',
    icon: Flow,
  },
]

/** The editor shortcut a key press names: Ctrl/Cmd+S (Caps-Lock S too)
 * or Ctrl/Cmd+Enter. */
function shortcut(e: KeyboardEvent): 'save' | 'run' | null {
  if (!(e.ctrlKey || e.metaKey)) return null
  const key = e.key.toLowerCase()
  return key === 's' ? 'save' : key === 'enter' ? 'run' : null
}

/** The editor's Ctrl/Cmd+S save and Ctrl/Cmd+Enter run. Ctrl/Cmd+S never
 * reaches the browser, whose own Save would download the page; nothing
 * fires under an overlay, mid-IME composition, on a document that cannot
 * be written or while it is busy; the pending edit is flushed first. */
export function editorKeys(
  ed: DocumentEditor,
  handlers: { save: () => void; run?: () => void },
): (e: KeyboardEvent) => void {
  return (e) => {
    const which = shortcut(e)
    if (which === 'save') e.preventDefault()
    if (!which || e.isComposing || overlayOpen()) return
    const act = handlers[which]
    if (!act || !ed.canWrite) return
    e.preventDefault()
    if (ed.busy) return
    ed.flush()
    act()
  }
}

/** 'new' is a blank or handed-over document, 'failed' one that never
 * arrived - which must not be saved over the file it stands in for. */
export type LoadState = 'new' | 'loading' | 'loaded' | 'failed'

export type LoadOptions = {
  etag?: string | null
  path?: string | null
  writable?: boolean
}

/** The document as the server holds it now, read again on a feed move */
type Found<T> = {
  doc: T
  etag: string | null
  writable: boolean
}

/** A re-read: the server's copy, or `gone` when the file is not there */
export type RemoteRead<T extends object = object> =
  (Found<T> & { gone?: undefined }) | { gone: true }

/** What a page's flushers are told: `quiet` when nobody asked to save,
 * so a draft that does not parse is held without a toast */
export type Flusher = (options?: { quiet?: boolean }) => void

/** A re-read, with the version of the editor and the path it was asked at */
type Arrival<T extends object> = RemoteRead<T> & {
  version: number
  path: string | null
}

/** The toast an unedited document's reload shows */
export const REMOTE_RELOADED = 'Updated by an agent or another tab'

// The views that show the JSON draft, which a parse failure keeps open
const JSON_VIEWS: readonly EditorView[] = ['json', 'split']

/** The folder picker's value for "a folder that does not exist yet". */
export const NEW_FOLDER = '__new__'

function storedView(
  key: string,
  views: readonly EditorView[],
  legacyView?: () => EditorView | null,
): EditorView {
  try {
    const stored = localStorage.getItem(key) as EditorView | null
    if (stored && views.includes(stored)) return stored
    return legacyView?.() ?? views[0]
  } catch {
    return views[0]
  }
}

type TextField = HTMLInputElement | HTMLTextAreaElement

function isTextField(el: HTMLElement): el is TextField {
  return el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement
}

function caretOf(el: HTMLElement): [number | null, number | null] | null {
  return isTextField(el) ? [el.selectionStart, el.selectionEnd] : null
}

/** The field a re-render put in place of `was`: the same id, else name. */
function successorOf(was: HTMLElement, root: HTMLElement | null) {
  const name = was.getAttribute('name')
  const selector = was.id
    ? `#${CSS.escape(was.id)}`
    : name
      ? `[name="${CSS.escape(name)}"]`
      : ''
  return selector ? root?.querySelector<HTMLElement>(selector) : null
}

// Every document an editor opens - another file, a newer copy, a new
// draft - counts here; an edit in place does not
let opened = 0

/** An editor's Undo is for the document it was made in: one opened since
 * refuses it, so it never lands in another workflow */
export const OPEN_DOCUMENT: UndoTarget = {
  now: () => opened,
  away: 'Nothing undone: another workflow, or a newer copy of this one, has opened since.',
}

export class DocumentEditor<T extends object = object> {
  // Empty only until the first load or startNew, which both pages do before
  // anything reads it
  doc = $state<T>({} as T)
  // The document as last loaded or saved, serialized; '' until one loads,
  // so nothing reads as dirty before there is anything to compare
  baseline = $state('')
  jsonDraft = $state('')
  jsonParseFailed = $state(false)
  view = $state<EditorView>('form')
  busy = $state(false)
  saveName = $state('')
  folder = $state('')
  newFolder = $state('')
  loadState = $state<LoadState>('new')
  loadError = $state<unknown>(null)
  // The ETag the document was read (or last saved) at, the library path it
  // came from, and whether that origin takes writes in place
  etag = $state<string | null>(null)
  loadedPath = $state<string | null>(null)
  writable = $state(true)
  // Whether the server's copy moved on under unsaved edits, or the file
  // was deleted (watchRemote)
  remote = $state<'same' | 'diverged' | 'gone'>('same')
  // How many times the server's copy replaced the document on screen
  remoteLoads = $state(0)

  readonly canWrite = $derived(
    this.loadState === 'new' || this.loadState === 'loaded',
  )

  readonly dirty = $derived(
    this.baseline !== '' &&
      JSON.stringify($state.snapshot(this.doc)) !== this.baseline,
  )

  // Not reactive: nothing renders from it
  #root: HTMLElement | null = null
  #composing = false

  /** The page's editing surface: a flush commits the field focused in it.
   * Setting it follows the element's IME composition, which a blur ends. */
  get root(): HTMLElement | null {
    return this.#root
  }
  set root(el: HTMLElement | null) {
    this.#root?.removeEventListener('compositionstart', this.#compose)
    this.#root?.removeEventListener('compositionend', this.#compose)
    this.#root?.removeEventListener('focusout', this.#compose)
    this.#root = el
    this.#composing = false
    el?.addEventListener('compositionstart', this.#compose)
    el?.addEventListener('compositionend', this.#compose)
    // A field that leaves mid-composition (removed, or tabbed away) ends it
    el?.addEventListener('focusout', this.#compose)
  }

  #compose = (event: Event) => {
    this.#composing = event.type === 'compositionstart'
  }

  #viewKey: string
  // Not reactive: nothing renders from it
  #flushers: Flusher[] = []
  // The newer read a diverged document holds for Load theirs, and the ETag
  // Keep mine declined; neither renders
  #theirs: Found<T> | null = null
  #declined: string | null = null
  // Moved by every load and save, so a re-read begun before one is dropped
  #version = 0
  // A feed move skipped (or a re-read dropped) while `busy`: read once it
  // clears, since no later move comes for that write
  #missed = false

  constructor({
    viewKey,
    views,
    legacyView,
    label,
  }: {
    viewKey: string
    views: readonly EditorView[]
    legacyView?: () => EditorView | null
    /** The file being edited, as the leave dialog names it */
    label: () => string
  }) {
    this.#viewKey = viewKey
    this.view = storedView(viewKey, views, legacyView)

    // Mirror the document into the JSON surfaces. A failed parse pins the
    // raw text so a broken edit isn't regenerated out from under the user
    // before they can fix it
    $effect(() => {
      const pretty = JSON.stringify($state.snapshot(this.doc), null, 2)
      if (!this.jsonParseFailed) this.jsonDraft = pretty
    })

    // Unsaved edits should survive an accidental tab close. They are read
    // inside the handler only, so the listener registers exactly once
    $effect(() => {
      const guard = (event: BeforeUnloadEvent) => {
        // quiet: a toast raised while the page unloads is never read
        if (this.unsaved({ quiet: true })) event.preventDefault()
      }
      window.addEventListener('beforeunload', guard)
      return () => window.removeEventListener('beforeunload', guard)
    })

    // Every in-app exit (sidebar, Back, a link) asks while edits are unsaved
    $effect(() =>
      addLeaveGuard(
        () =>
          !this.unsaved() ||
          confirmDialog(`Leave without saving your changes to ${label()}?`, {
            confirmLabel: 'Leave',
            cancelLabel: 'Keep editing',
            danger: true,
          }),
      ),
    )
  }

  /** Run `fn` on every flush; returns its removal. */
  registerFlush(fn: Flusher): () => void {
    this.#flushers.push(fn)
    return () => {
      this.#flushers = this.#flushers.filter((f) => f !== fn)
    }
  }

  /** Push every pending edit into the document now: the focused field's,
   * which a browser commits on blur (its `change`), then every debounced
   * one. The field gets its focus back once the commit has rendered, so
   * typing carries on; mid-composition it is not blurred at all. `quiet`
   * holds a draft that does not parse without a toast. */
  flush({ quiet = false } = {}) {
    const active = document.activeElement
    if (
      !this.#composing &&
      active instanceof HTMLElement &&
      this.#root?.contains(active)
    ) {
      active.blur()
      void this.#refocus(active)
    }
    for (const fn of [...this.#flushers]) fn({ quiet })
  }

  async #refocus(was: HTMLElement) {
    const caret = caretOf(was)
    await tick()
    const node = was.isConnected ? was : successorOf(was, this.#root)
    if (!node) return
    // Focus that moved on meanwhile (a dialog, a click) is not ours to take
    const now = document.activeElement
    if (now && now !== document.body && now !== was) return
    node.focus({ preventScroll: true })
    if (caret && isTextField(node)) {
      try {
        node.setSelectionRange(caret[0], caret[1])
      } catch {
        /* a type with no selection */
      }
    }
  }

  /** Whether leaving now would lose anything: an edit not yet saved, once
   * every pending one is in, or a JSON draft that never parsed. */
  unsaved({ quiet = false } = {}): boolean {
    this.flush({ quiet })
    return this.dirty || this.jsonParseFailed
  }

  setView(next: EditorView) {
    this.flush()
    if (this.jsonParseFailed && !JSON_VIEWS.includes(next)) {
      notify.error('Fix the JSON before switching view', 'json-parse')
      return
    }
    this.view = next
    try {
      localStorage.setItem(this.#viewKey, next)
    } catch {
      /* session only */
    }
  }

  /** Take `raw` as the document if it parses; `quiet` pins a failure
   * without the toast, for a draft still being typed. */
  applyJson(raw: string, { quiet = false } = {}) {
    this.jsonDraft = raw
    try {
      this.doc = JSON.parse(raw)
      this.jsonParseFailed = false
      notify.dismiss('json-parse')
    } catch (e) {
      this.jsonParseFailed = true
      if (!quiet)
        notify.error(
          `JSON: ${describeError(e).detail ?? describeError(e).title}`,
          'json-parse',
        )
    }
  }

  /** A read of the document has started. */
  beginLoad() {
    this.loadState = 'loading'
    this.loadError = null
  }

  /** Open `doc` as the unedited document, read at `etag` from `path`. */
  load(
    doc: T,
    { etag = null, path = null, writable = true }: LoadOptions = {},
  ) {
    this.doc = doc
    this.baseline = JSON.stringify(doc)
    opened++
    // The last document's broken draft is not this one's: the JSON view
    // mirrors the document just opened
    this.jsonParseFailed = false
    notify.dismiss('json-parse')
    this.loadState = 'loaded'
    this.loadError = null
    this.etag = etag
    this.loadedPath = path
    this.writable = writable
    this.#settled()
  }

  /** The document on screen is the server's again: no banner, no held
   * read, and any re-read in flight is from before */
  #settled() {
    this.#version++
    this.#theirs = null
    this.#declined = null
    this.remote = 'same'
  }

  /** Follow the server's copy of the document through the `kind` feed,
   * re-reading it with `read` (header above). Call during component init. */
  watchRemote({
    kind,
    read,
  }: {
    kind: ChangeKind
    read: () => Promise<RemoteRead<T>>
  }): void {
    const reread = resource(() => this.#reread(read), {
      watch: [kind],
      lazy: true,
    })
    $effect(() => {
      const arrived = reread.data
      if (arrived) untrack(() => this.#arrived(arrived))
    })
    // A save's own move lands here too; its etag matches, so it is no news
    $effect(() => {
      if (this.busy || this.loadState !== 'loaded') return
      untrack(() => {
        if (!this.#missed) return
        this.#missed = false
        void reread.reload()
      })
    })
  }

  /** Nothing to compare while no document is open or a save is writing */
  async #reread(
    read: () => Promise<RemoteRead<T>>,
  ): Promise<Arrival<T> | null> {
    if (this.busy) this.#missed = true
    if (this.loadState !== 'loaded' || this.busy) return null
    const version = this.#version
    const path = this.loadedPath
    return { ...(await read()), version, path }
  }

  /** Whether `read` is about the document on screen, as it is now */
  #current(read: Arrival<T>): boolean {
    return (
      read.version === this.#version &&
      read.path === this.loadedPath &&
      this.loadState === 'loaded' &&
      !this.busy
    )
  }

  #arrived(read: Arrival<T>) {
    if (this.busy) this.#missed = true
    if (!this.#current(read)) return
    if (read.gone) {
      this.#theirs = null
      this.remote = 'gone'
      return
    }
    if (read.etag === this.etag || read.etag === this.#declined) {
      // The file is back as it was read: nothing was lost after all
      if (this.remote === 'gone') this.remote = 'same'
      return
    }
    // Text mid-composition never reaches `doc`, so it counts as an edit
    if (this.#composing || this.unsaved({ quiet: true })) {
      this.#theirs = read
      this.remote = 'diverged'
      return
    }
    this.load(read.doc, read)
    this.remoteLoads++
    notify.success(REMOTE_RELOADED)
  }

  /** Load theirs: the newer read replaces the edits. */
  takeTheirs() {
    const theirs = this.#theirs
    if (theirs) {
      this.load(theirs.doc, theirs)
      this.remoteLoads++
    }
    this.remote = 'same'
  }

  /** Keep mine: the edits stay, and so does the ETag they were read at, so
   * the next save asks before it replaces the newer copy. */
  keepMine() {
    this.#declined = this.#theirs?.etag ?? null
    this.#theirs = null
    this.remote = 'same'
  }

  /** The read failed: nothing to edit, and nothing a save may write. */
  failLoad(error: unknown) {
    this.loadState = 'failed'
    this.loadError = error
  }

  /** Open `doc` as a document no file holds yet. */
  startNew(doc: T) {
    this.load(doc)
    this.loadState = 'new'
  }

  /** What a save to `path` insists on: the file still at the ETag this
   * document was read at when it is that file and its origin takes writes,
   * else that nothing is there yet - a new name, or a read-only origin's
   * document whose save lands as a new copy in front of it, or a file
   * deleted since it was read, which the save writes back. */
  preconditions(path: string): WritePreconditions {
    if (path !== this.loadedPath || !this.writable || this.remote === 'gone')
      return { createOnly: true }
    return this.etag ? { ifMatch: this.etag } : {}
  }

  /** The document as it is now, serialized as the baseline is. */
  serialized(): string {
    return JSON.stringify($state.snapshot(this.doc))
  }

  /** Record `baseline` (the document as it is now) as the saved one. */
  markSaved(baseline: string = this.serialized()) {
    this.baseline = baseline
    this.#settled()
  }

  /** The folder a save lands in - a new folder's typed name, trimmed. */
  directory(): string {
    return this.folder === NEW_FOLDER ? this.newFolder.trim() : this.folder
  }

  /** Where a save lands, or null while the name or a new folder's name is
   * missing or not one path segment. Pure: it renders in the save bar. */
  savePath(): string | null {
    if (!this.saveName) return null
    const directory = this.directory()
    if (this.folder === NEW_FOLDER && !isNameSegment(directory)) return null
    return directory ? `${directory}/${this.saveName}` : this.saveName
  }

  /** After a save into a new folder, that folder is the one picked. */
  commitNewFolder() {
    if (this.folder !== NEW_FOLDER) return
    this.folder = this.newFolder.trim()
    this.newFolder = ''
  }

  /** The one-shot hand-off another page left in session storage - a
   * duplicate, or a definition from image metadata - and the folder it
   * came from. Both keys are cleared; null when there is no readable one,
   * so a plain "New" stays a blank slate. */
  takeImport(importKey: string, folderKey: string): T | null {
    this.folder = sessionStorage.getItem(folderKey) ?? ''
    sessionStorage.removeItem(folderKey)
    const imported = sessionStorage.getItem(importKey)
    if (!imported) return null
    sessionStorage.removeItem(importKey)
    try {
      return JSON.parse(imported)
    } catch {
      return null
    }
  }
}
