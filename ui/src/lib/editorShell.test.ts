// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render } from '@testing-library/svelte'
import { flushSync, tick } from 'svelte'
import EditorShellHarness from './EditorShellHarness.svelte'
import {
  editorKeys,
  type DocumentEditor,
  type EditorView,
} from './editorShell.svelte'
import { holdLayer } from './ui/layers.svelte'
import { notify } from './toast'
import { addLeaveGuard } from './router.svelte'
import { confirmDialog } from './confirm.svelte'
import { changeOnBlur } from './test/changeOnBlur'
import { feed } from './test/feedMock'
import { saveDocument } from './documentSave'
import RemoteChanged from './ui/RemoteChanged.svelte'

vi.mock('./toast', () => ({
  notify: { error: vi.fn(), success: vi.fn(), dismiss: vi.fn() },
}))
vi.mock('./router.svelte', () => ({ addLeaveGuard: vi.fn(() => vi.fn()) }))
vi.mock('./confirm.svelte', () => ({ confirmDialog: vi.fn() }))
vi.mock('./changes.svelte', async () => ({
  changes: (await import('./test/feedMock')).feed.changes,
}))

const KEY = 'test-editor-view'

type Shell = DocumentEditor<{ text?: string }>

function mount(
  views: readonly EditorView[] = ['form', 'split', 'json'],
  legacyView?: () => EditorView | null,
): Shell {
  let shell: Shell | undefined
  render(EditorShellHarness, {
    viewKey: KEY,
    views,
    legacyView,
    label: () => 'portraits/hero',
    onready: (s: Shell) => (shell = s),
  })
  flushSync()
  return shell!
}

beforeEach(() => {
  vi.clearAllMocks()
  localStorage.clear()
  sessionStorage.clear()
})
afterEach(() => cleanup())

it('opens on the stored view and stores the one picked', () => {
  localStorage.setItem(KEY, 'json')
  const shell = mount()
  expect(shell.view).toBe('json')
  shell.setView('split')
  expect(shell.view).toBe('split')
  expect(localStorage.getItem(KEY)).toBe('split')
})

it('falls back to the legacy preference, then the first view', () => {
  localStorage.setItem(KEY, 'flow')
  expect(mount(['form', 'split', 'json'], () => 'split').view).toBe('split')
  cleanup()
  expect(mount(['form', 'split', 'json'], () => null).view).toBe('form')
})

it('mirrors the document into the JSON draft', () => {
  const shell = mount()
  shell.load({ text: 'a' })
  flushSync()
  expect(JSON.parse(shell.jsonDraft)).toEqual({ text: 'a' })
  shell.doc.text = 'b'
  flushSync()
  expect(JSON.parse(shell.jsonDraft)).toEqual({ text: 'b' })
})

it('pins a JSON draft that does not parse, and leaves the document alone', () => {
  const shell = mount()
  shell.load({ text: 'a' })
  flushSync()
  shell.applyJson('{ broken')
  flushSync()
  expect(shell.jsonParseFailed).toBe(true)
  expect(shell.jsonDraft).toBe('{ broken')
  expect(shell.doc).toEqual({ text: 'a' })
  shell.applyJson('{"text": "c"}')
  flushSync()
  expect(shell.jsonParseFailed).toBe(false)
  expect(shell.doc).toEqual({ text: 'c' })
})

it('is dirty between an edit and the save that records it', () => {
  const shell = mount()
  shell.load({ text: 'a' })
  expect(shell.dirty).toBe(false)
  shell.doc.text = 'b'
  expect(shell.dirty).toBe(true)
  shell.markSaved()
  expect(shell.dirty).toBe(false)
})

it('builds the save path from the folder, a new folder and the name', () => {
  const shell = mount()
  expect(shell.savePath()).toBeNull()
  shell.saveName = 'hero'
  expect(shell.savePath()).toBe('hero')
  shell.folder = 'portraits'
  expect(shell.savePath()).toBe('portraits/hero')
  shell.folder = '__new__'
  shell.newFolder = ' fresh '
  expect(shell.directory()).toBe('fresh')
  expect(shell.savePath()).toBe('fresh/hero')
  shell.newFolder = 'not/one'
  expect(shell.savePath()).toBeNull()
})

it('turns a new folder into the picked one once it exists', () => {
  const shell = mount()
  shell.folder = '__new__'
  shell.newFolder = ' fresh '
  shell.commitNewFolder()
  expect(shell.folder).toBe('fresh')
  expect(shell.newFolder).toBe('')
  shell.commitNewFolder()
  expect(shell.folder).toBe('fresh')
})

it('takes a one-shot hand-off from session storage', () => {
  sessionStorage.setItem('imp', '{"text": "copied"}')
  sessionStorage.setItem('fold', 'portraits')
  const shell = mount()
  expect(shell.takeImport('imp', 'fold')).toEqual({ text: 'copied' })
  expect(shell.folder).toBe('portraits')
  expect(sessionStorage.getItem('imp')).toBeNull()
  expect(sessionStorage.getItem('fold')).toBeNull()
  expect(shell.takeImport('imp', 'fold')).toBeNull()
  expect(shell.folder).toBe('')
})

it('drops an unreadable hand-off', () => {
  sessionStorage.setItem('imp', '{ broken')
  const shell = mount()
  expect(shell.takeImport('imp', 'fold')).toBeNull()
  expect(sessionStorage.getItem('imp')).toBeNull()
})

it('guards a tab close only while dirty', () => {
  const shell = mount()
  shell.load({ text: 'a' })
  flushSync()
  const unload = () => {
    const event = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(event)
    return event.defaultPrevented
  }
  expect(unload()).toBe(false)
  shell.doc.text = 'b'
  expect(unload()).toBe(true)
})

it('flush runs every registered flusher and a removed one is not run', () => {
  const shell = mount()
  const a = vi.fn()
  const b = vi.fn()
  shell.registerFlush(a)
  const removeB = shell.registerFlush(b)
  shell.flush()
  expect(a).toHaveBeenCalledTimes(1)
  expect(b).toHaveBeenCalledTimes(1)
  removeB()
  shell.flush()
  expect(a).toHaveBeenCalledTimes(2)
  expect(b).toHaveBeenCalledTimes(1)
})

it('a failed load cannot write', () => {
  const shell = mount()
  expect(shell.loadState).toBe('new')
  expect(shell.canWrite).toBe(true)
  shell.beginLoad()
  expect(shell.loadState).toBe('loading')
  expect(shell.canWrite).toBe(false)
  const error = new Error('gone')
  shell.failLoad(error)
  expect(shell.loadState).toBe('failed')
  expect(shell.loadError).toBe(error)
  expect(shell.canWrite).toBe(false)
  shell.startNew({ text: '' })
  expect(shell.loadState).toBe('new')
  expect(shell.canWrite).toBe(true)
})

it('preconditions: if-match for the loaded writable path, create-only for a new path', () => {
  const shell = mount()
  expect(shell.preconditions('hero')).toEqual({ createOnly: true })
  shell.load({ text: 'a' }, { etag: '"abc"', path: 'hero', writable: true })
  expect(shell.loadState).toBe('loaded')
  expect(shell.etag).toBe('"abc"')
  expect(shell.loadedPath).toBe('hero')
  expect(shell.preconditions('hero')).toEqual({ ifMatch: '"abc"' })
  expect(shell.preconditions('other')).toEqual({ createOnly: true })
})

it('a document from a read-only origin saves create-only', () => {
  const shell = mount()
  shell.load({ text: 'a' }, { etag: '"abc"', path: 'hero', writable: false })
  expect(shell.preconditions('hero')).toEqual({ createOnly: true })
})

it('setView flushes, and refuses to leave JSON while it does not parse', () => {
  const shell = mount()
  shell.load({ text: 'a' })
  const flusher = vi.fn()
  shell.registerFlush(flusher)
  shell.setView('json')
  expect(flusher).toHaveBeenCalledTimes(1)
  shell.applyJson('{ broken')
  shell.setView('form')
  expect(flusher).toHaveBeenCalledTimes(2)
  expect(shell.view).toBe('json')
  expect(notify.error).toHaveBeenLastCalledWith(
    'Fix the JSON before switching view',
    'json-parse',
  )
  shell.applyJson('{"text": "b"}')
  shell.setView('form')
  expect(shell.view).toBe('form')
})

it('a quiet parse failure does not toast', () => {
  const shell = mount()
  shell.applyJson('{ broken', { quiet: true })
  expect(shell.jsonParseFailed).toBe(true)
  expect(notify.error).not.toHaveBeenCalled()
})

it('asks before leaving while dirty', async () => {
  const shell = mount()
  shell.load({ text: 'a' })
  flushSync()
  const guard = vi.mocked(addLeaveGuard).mock.calls[0][0]
  expect(await guard()).toBe(true)
  expect(confirmDialog).not.toHaveBeenCalled()
  shell.doc.text = 'b'
  vi.mocked(confirmDialog).mockResolvedValueOnce(false)
  expect(await guard()).toBe(false)
  expect(confirmDialog).toHaveBeenCalledWith(
    'Leave without saving your changes to portraits/hero?',
    { confirmLabel: 'Leave', cancelLabel: 'Keep editing', danger: true },
  )
  vi.mocked(confirmDialog).mockResolvedValueOnce(true)
  expect(await guard()).toBe(true)
})

it('removes its leave guard when the component is destroyed', () => {
  mount()
  const remove = vi.mocked(addLeaveGuard).mock.results[0].value
  cleanup()
  expect(remove).toHaveBeenCalled()
})

/** A field inside the editor's root that commits on change, as the form
 * view's fields do, focused with `typed` in it and no blur yet. */
function typedField(shell: Shell, typed: string) {
  const root = document.createElement('div')
  const field = document.createElement('input')
  field.addEventListener('change', () => (shell.doc.text = field.value))
  root.append(field)
  document.body.append(root)
  shell.root = root
  field.focus()
  field.value = typed
  return { root, field }
}

describe('flush and the leave guard see every edit', () => {
  let uninstall = () => {}
  beforeEach(() => (uninstall = changeOnBlur()))
  afterEach(() => {
    uninstall()
    document.body.replaceChildren()
  })

  it('flush commits the field still focused inside the editor', async () => {
    const shell = mount()
    shell.load({ text: 'a' })
    const { field } = typedField(shell, 'typed')
    shell.flush()
    expect(shell.doc.text).toBe('typed')
    // the caret stays where the user was typing
    await vi.waitFor(() => expect(document.activeElement).toBe(field))
  })

  it('flush does not blur a field mid-composition', () => {
    const shell = mount()
    shell.load({ text: 'a' })
    const { field } = typedField(shell, 'typed')
    const flusher = vi.fn()
    shell.registerFlush(flusher)
    const blurred = vi.fn()
    field.addEventListener('blur', blurred)
    field.dispatchEvent(new Event('compositionstart', { bubbles: true }))
    shell.flush()
    expect(blurred).not.toHaveBeenCalled()
    expect(flusher).toHaveBeenCalledTimes(1)
    field.dispatchEvent(new Event('compositionend', { bubbles: true }))
    shell.flush()
    expect(blurred).toHaveBeenCalledTimes(1)
  })

  it('flush restores focus to a field the commit re-rendered', async () => {
    const shell = mount()
    shell.load({ text: 'a' })
    const root = document.createElement('div')
    const field = document.createElement('input')
    field.id = 'title'
    // the blur commit re-renders the field as a new node with the same id
    field.addEventListener('blur', () => {
      const next = document.createElement('input')
      next.id = 'title'
      next.value = field.value
      field.replaceWith(next)
    })
    root.append(field)
    document.body.append(root)
    shell.root = root
    field.focus()
    field.value = 'typed'
    field.setSelectionRange(2, 4)

    shell.flush()

    const now = root.querySelector('input') as HTMLInputElement
    expect(now).not.toBe(field)
    await vi.waitFor(() => expect(document.activeElement).toBe(now))
    expect([now.selectionStart, now.selectionEnd]).toEqual([2, 4])
  })

  it('a late refocus never takes focus from where it moved', async () => {
    const shell = mount()
    shell.load({ text: 'a' })
    const { field } = typedField(shell, 'typed')
    const elsewhere = document.createElement('button')
    document.body.append(elsewhere)
    shell.flush()
    elsewhere.focus()
    await tick()
    await tick()
    expect(document.activeElement).toBe(elsewhere)
    expect(document.activeElement).not.toBe(field)
  })

  it('a composition cut short by the field leaving does not stick', () => {
    const shell = mount()
    shell.load({ text: 'a' })
    const { field } = typedField(shell, 'typed')
    const blurred = vi.fn()
    field.addEventListener('blur', blurred)
    field.dispatchEvent(new Event('compositionstart', { bubbles: true }))
    field.dispatchEvent(new Event('focusout', { bubbles: true }))
    field.focus()
    shell.flush()
    expect(blurred).toHaveBeenCalledTimes(1)
  })

  it('flush leaves a field outside the editor focused and alone', () => {
    const shell = mount()
    shell.load({ text: 'a' })
    shell.root = document.createElement('div')
    const outside = document.createElement('input')
    const blurred = vi.fn()
    outside.addEventListener('blur', blurred)
    document.body.append(outside)
    outside.focus()
    shell.flush()
    expect(blurred).not.toHaveBeenCalled()
    expect(document.activeElement).toBe(outside)
  })

  it('the leave guard asks for an edit still in a focused field', async () => {
    const shell = mount()
    shell.load({ text: 'a' })
    flushSync()
    typedField(shell, 'typed')
    const guard = vi.mocked(addLeaveGuard).mock.calls[0][0]
    vi.mocked(confirmDialog).mockResolvedValueOnce(false)
    expect(await guard()).toBe(false)
    expect(confirmDialog).toHaveBeenCalledTimes(1)
  })

  it('the leave guard asks for a pending debounced edit', async () => {
    const shell = mount()
    shell.load({ text: 'a' })
    flushSync()
    shell.registerFlush(() => (shell.doc.text = 'pending'))
    const guard = vi.mocked(addLeaveGuard).mock.calls[0][0]
    vi.mocked(confirmDialog).mockResolvedValueOnce(false)
    expect(await guard()).toBe(false)
    expect(confirmDialog).toHaveBeenCalledTimes(1)
  })
})

it('a JSON draft that does not parse is guarded on leave and on tab close', async () => {
  const shell = mount()
  shell.load({ text: 'a' })
  flushSync()
  shell.applyJson('{ broken', { quiet: true })
  expect(shell.dirty).toBe(false)
  const guard = vi.mocked(addLeaveGuard).mock.calls[0][0]
  vi.mocked(confirmDialog).mockResolvedValueOnce(false)
  expect(await guard()).toBe(false)
  expect(confirmDialog).toHaveBeenCalledTimes(1)
  const event = new Event('beforeunload', { cancelable: true })
  window.dispatchEvent(event)
  expect(event.defaultPrevented).toBe(true)
})

it.each([
  ['load', (shell: Shell) => shell.load({ text: 'b' })],
  ['startNew', (shell: Shell) => shell.startNew({ text: 'b' })],
])("%s drops the last document's broken JSON draft", (_, open) => {
  const shell = mount()
  shell.load({ text: 'a' })
  flushSync()
  shell.applyJson('{ broken')
  open(shell)
  flushSync()
  expect(shell.jsonParseFailed).toBe(false)
  expect(JSON.parse(shell.jsonDraft)).toEqual({ text: 'b' })
  expect(notify.dismiss).toHaveBeenLastCalledWith('json-parse')
})

describe('watchRemote', () => {
  type Read = {
    doc: Record<string, any>
    etag: string | null
    writable: boolean
  }
  const theirs: Read = { doc: { text: 'theirs' }, etag: '"e2"', writable: true }

  /** An editor watching `prompts`, opened on 'hero' at "e1" */
  function watching(read: () => Promise<Read>) {
    let shell: Shell | undefined
    render(EditorShellHarness, {
      viewKey: KEY,
      views: ['form', 'json'],
      label: () => 'hero',
      remote: { kind: 'prompts', read },
      onready: (s: Shell) => (shell = s),
    })
    flushSync()
    shell!.load({ text: 'mine' }, { etag: '"e1"', path: 'hero' })
    return shell!
  }

  /** The feed moves `prompts`, and the re-read lands */
  async function moved() {
    feed.move('default', 'prompts')
    await settled()
  }

  /** Effects run, and any re-read they began lands */
  async function settled() {
    flushSync()
    for (let i = 0; i < 5; i++) await tick()
    flushSync()
  }

  it('an unedited document reloads on a move with a newer etag', async () => {
    const read = vi.fn().mockResolvedValue(theirs)
    const shell = watching(read)
    await moved()
    expect(read).toHaveBeenCalledTimes(1)
    expect(shell.doc).toEqual({ text: 'theirs' })
    expect(shell.etag).toBe('"e2"')
    expect(shell.loadedPath).toBe('hero')
    expect(shell.dirty).toBe(false)
    expect(shell.remote).toBe('same')
    expect(notify.success).toHaveBeenCalledWith(
      'Updated by an agent or another tab',
    )
  })

  it('an edited document gets the banner, and Keep mine leaves the conflict to save', async () => {
    const shell = watching(vi.fn().mockResolvedValue(theirs))
    shell.doc.text = 'edited'
    await moved()
    expect(shell.remote).toBe('diverged')
    expect(shell.doc).toEqual({ text: 'edited' })
    expect(notify.success).not.toHaveBeenCalled()
    shell.keepMine()
    expect(shell.remote).toBe('same')
    expect(shell.doc).toEqual({ text: 'edited' })
    // The next save still insists on the version it read: stale_write
    expect(shell.etag).toBe('"e1"')
    expect(shell.preconditions('hero')).toEqual({ ifMatch: '"e1"' })
  })

  it('Load theirs replaces the edits with the newer read', async () => {
    const shell = watching(vi.fn().mockResolvedValue(theirs))
    shell.doc.text = 'edited'
    await moved()
    shell.takeTheirs()
    expect(shell.remote).toBe('same')
    expect(shell.doc).toEqual({ text: 'theirs' })
    expect(shell.etag).toBe('"e2"')
    expect(shell.dirty).toBe(false)
  })

  it('the same etag does nothing', async () => {
    const shell = watching(
      vi.fn().mockResolvedValue({ ...theirs, etag: '"e1"' }),
    )
    shell.doc.text = 'edited'
    await moved()
    expect(shell.remote).toBe('same')
    expect(shell.doc).toEqual({ text: 'edited' })
    expect(notify.success).not.toHaveBeenCalled()
  })

  it('no reload while a save is in flight', async () => {
    let land: (r: Read) => void = () => {}
    const read = vi
      .fn()
      .mockReturnValueOnce(new Promise<Read>((r) => (land = r)))
    const shell = watching(read)
    // A read begun before the save began, landing after it started
    feed.move('default', 'prompts')
    await tick()
    shell.busy = true
    land(theirs)
    for (let i = 0; i < 5; i++) await tick()
    expect(shell.doc).toEqual({ text: 'mine' })
    expect(shell.remote).toBe('same')
  })

  it('a move while busy is read once busy clears', async () => {
    const read = vi.fn().mockResolvedValue(theirs)
    const shell = watching(read)
    shell.doc.text = 'edited'
    shell.busy = true
    await moved()
    expect(read).not.toHaveBeenCalled()
    expect(shell.remote).toBe('same')
    shell.busy = false
    await settled()
    expect(read).toHaveBeenCalledTimes(1)
    expect(shell.remote).toBe('diverged')
    expect(shell.doc).toEqual({ text: 'edited' })
  })

  it('an unedited document skipped while busy reloads once busy clears', async () => {
    const read = vi.fn().mockResolvedValue(theirs)
    const shell = watching(read)
    shell.busy = true
    await moved()
    shell.busy = false
    await settled()
    expect(shell.doc).toEqual({ text: 'theirs' })
    expect(notify.success).toHaveBeenCalledWith(
      'Updated by an agent or another tab',
    )
  })

  it("a save's own move, re-read after busy clears, raises nothing", async () => {
    const read = vi.fn().mockResolvedValue({ ...theirs, etag: '"e2"' })
    const shell = watching(read)
    shell.doc.text = 'edited'
    shell.busy = true
    // The save's write moves the feed while it is still in flight
    await moved()
    shell.markSaved()
    shell.etag = '"e2"'
    shell.busy = false
    await settled()
    expect(read).toHaveBeenCalledTimes(1)
    expect(shell.remote).toBe('same')
    expect(shell.doc).toEqual({ text: 'edited' })
    expect(notify.success).not.toHaveBeenCalled()
  })

  it('text mid-composition is held as an edit, never loaded over', async () => {
    const shell = watching(vi.fn().mockResolvedValue(theirs))
    const root = document.createElement('div')
    document.body.append(root)
    shell.root = root
    root.dispatchEvent(new CompositionEvent('compositionstart'))
    await moved()
    expect(shell.remote).toBe('diverged')
    expect(shell.doc).toEqual({ text: 'mine' })
    expect(notify.success).not.toHaveBeenCalled()
    root.remove()
  })

  it("a new document, once saved, follows the server's copy", async () => {
    const read = vi.fn().mockResolvedValue(theirs)
    const shell = watching(read)
    shell.startNew({ text: 'fresh' })
    await saveDocument(shell, {
      path: 'hero',
      label: 'hero',
      write: async () => ({ etag: '"e1"' }),
    })
    // Unedited since the save: the agent's write reloads it, with the toast
    await moved()
    expect(read).toHaveBeenCalledTimes(1)
    expect(shell.doc).toEqual({ text: 'theirs' })
    expect(notify.success).toHaveBeenCalledWith(
      'Updated by an agent or another tab',
    )
  })

  it('a new document saved then edited gets the banner on a remote write', async () => {
    const shell = watching(vi.fn().mockResolvedValue(theirs))
    shell.startNew({ text: 'fresh' })
    await saveDocument(shell, {
      path: 'hero',
      label: 'hero',
      write: async () => ({ etag: '"e1"' }),
    })
    shell.doc.text = 'edited after the save'
    await moved()
    expect(shell.remote).toBe('diverged')
    expect(shell.doc).toEqual({ text: 'edited after the save' })
  })

  it('nothing is read until a document is loaded', async () => {
    const read = vi.fn().mockResolvedValue(theirs)
    const shell = watching(read)
    shell.beginLoad()
    await moved()
    expect(read).not.toHaveBeenCalled()
  })

  it('a re-read that finds the file gone says it was deleted', async () => {
    const shell = watching(vi.fn().mockResolvedValue({ gone: true }))
    shell.doc.text = 'edited'
    await moved()
    expect(shell.remote).toBe('gone')
    // the edits stay on screen, and nothing claims a reload
    expect(shell.doc).toEqual({ text: 'edited' })
    expect(notify.success).not.toHaveBeenCalled()
    render(RemoteChanged, {
      label: 'hero',
      gone: true,
      ontheirs: vi.fn(),
      onmine: vi.fn(),
    })
    expect(
      document.querySelector('.bx--inline-notification[role="status"]')
        ?.textContent,
    ).toContain(
      'hero was deleted on the server. Save to write it back, or leave to discard your edits.',
    )
    expect(document.body.textContent).not.toContain('Load theirs')
  })

  it('a save over a deleted file creates it', async () => {
    const shell = watching(vi.fn().mockResolvedValue({ gone: true }))
    shell.doc.text = 'edited'
    await moved()
    expect(shell.preconditions('hero')).toEqual({ createOnly: true })
    const write = vi.fn(async () => ({ etag: '"e3"' }))
    expect(
      await saveDocument(shell, { path: 'hero', label: 'hero', write }),
    ).toBe('saved')
    expect(write).toHaveBeenCalledWith({ createOnly: true })
    expect(shell.remote).toBe('same')
    expect(shell.preconditions('hero')).toEqual({ ifMatch: '"e3"' })
  })

  it('a newer read never toasts a draft that does not parse', async () => {
    const shell = watching(vi.fn().mockResolvedValue(theirs))
    // The JSON editor's flusher: a draft typed quietly, applied on flush
    shell.registerFlush((options) => shell.applyJson('{ broken', options))
    shell.applyJson('{ broken', { quiet: true })
    await moved()
    expect(notify.error).not.toHaveBeenCalled()
    expect(shell.remote).toBe('diverged')
    expect(shell.jsonDraft).toBe('{ broken')
    expect(shell.doc).toEqual({ text: 'mine' })
  })

  it("the user's own save does not raise the banner", async () => {
    let land: (r: Read) => void = () => {}
    const read = vi
      .fn()
      .mockReturnValueOnce(new Promise<Read>((r) => (land = r)))
      .mockResolvedValue(theirs)
    const shell = watching(read)
    shell.doc.text = 'edited'
    // A read begun before the save, landing with the version it replaced
    feed.move('default', 'prompts')
    await tick()
    shell.markSaved()
    shell.etag = '"e2"'
    land({ ...theirs, etag: '"e1"' })
    for (let i = 0; i < 5; i++) await tick()
    expect(shell.remote).toBe('same')
    // The save's own move: the read is at the etag the save got back
    shell.doc.text = 'edited again'
    await moved()
    expect(shell.remote).toBe('same')
    expect(shell.doc).toEqual({ text: 'edited again' })
    expect(notify.success).not.toHaveBeenCalled()
  })
})

describe('editorKeys', () => {
  const press = (init: KeyboardEventInit) =>
    new KeyboardEvent('keydown', { cancelable: true, ...init })

  it('saves on Ctrl+S and on Caps-Lock S, and runs on Ctrl+Enter', () => {
    const ed = mount()
    ed.startNew({})
    const save = vi.fn()
    const run = vi.fn()
    const onkey = editorKeys(ed, { save, run })
    const ctrlS = press({ key: 's', ctrlKey: true })
    onkey(ctrlS)
    onkey(press({ key: 'S', metaKey: true }))
    expect(save).toHaveBeenCalledTimes(2)
    expect(ctrlS.defaultPrevented).toBe(true)
    onkey(press({ key: 'Enter', ctrlKey: true }))
    expect(run).toHaveBeenCalledTimes(1)
    onkey(press({ key: 's' }))
    expect(save).toHaveBeenCalledTimes(2)
  })

  it('Shift+Ctrl+S saves and Shift+Ctrl+Enter runs', () => {
    const ed = mount()
    ed.startNew({})
    const save = vi.fn()
    const run = vi.fn()
    const onkey = editorKeys(ed, { save, run })
    const shiftS = press({ key: 'S', ctrlKey: true, shiftKey: true })
    onkey(shiftS)
    onkey(press({ key: 'S', metaKey: true, shiftKey: true }))
    expect(save).toHaveBeenCalledTimes(2)
    expect(shiftS.defaultPrevented).toBe(true)
    const shiftEnter = press({ key: 'Enter', ctrlKey: true, shiftKey: true })
    onkey(shiftEnter)
    onkey(press({ key: 'Enter', metaKey: true, shiftKey: true }))
    expect(run).toHaveBeenCalledTimes(2)
    expect(shiftEnter.defaultPrevented).toBe(true)
  })

  it('ignores keys under an overlay, mid-composition and while busy', () => {
    const ed = mount()
    ed.startNew({})
    const save = vi.fn()
    const onkey = editorKeys(ed, { save })
    const release = holdLayer()
    onkey(press({ key: 's', ctrlKey: true }))
    release()
    onkey(press({ key: 's', ctrlKey: true, isComposing: true }))
    ed.busy = true
    onkey(press({ key: 's', ctrlKey: true }))
    ed.busy = false
    onkey(press({ key: 'Enter', ctrlKey: true }))
    expect(save).not.toHaveBeenCalled()
  })

  it('flushes before saving', () => {
    const ed = mount()
    ed.startNew({})
    const order: string[] = []
    ed.registerFlush(() => order.push('flush'))
    editorKeys(ed, { save: () => order.push('save') })(
      press({ key: 's', ctrlKey: true }),
    )
    expect(order).toEqual(['flush', 'save'])
  })

  it('Ctrl+S under a dialog never reaches the browser', () => {
    const ed = mount()
    ed.startNew({})
    const save = vi.fn()
    const onkey = editorKeys(ed, { save })
    const release = holdLayer()
    const underDialog = press({ key: 's', metaKey: true })
    onkey(underDialog)
    release()
    const composing = press({ key: 's', ctrlKey: true, isComposing: true })
    onkey(composing)
    expect(underDialog.defaultPrevented).toBe(true)
    expect(composing.defaultPrevented).toBe(true)
    expect(save).not.toHaveBeenCalled()
  })

  it('a read-only document ignores Ctrl+S', () => {
    // a document that never arrived takes no writes
    const ed = mount()
    ed.failLoad(new Error('gone'))
    const save = vi.fn()
    const run = vi.fn()
    const onkey = editorKeys(ed, { save, run })
    const ctrlS = press({ key: 's', ctrlKey: true })
    onkey(ctrlS)
    const ctrlEnter = press({ key: 'Enter', ctrlKey: true })
    onkey(ctrlEnter)
    expect(save).not.toHaveBeenCalled()
    expect(run).not.toHaveBeenCalled()
    // the browser's own Save still never opens; Ctrl+Enter is the page's
    expect(ctrlS.defaultPrevented).toBe(true)
    expect(ctrlEnter.defaultPrevented).toBe(false)
  })

  it('a busy skip still prevents the default', () => {
    const ed = mount()
    ed.startNew({})
    const save = vi.fn()
    const run = vi.fn()
    const onkey = editorKeys(ed, { save, run })
    ed.busy = true
    const ctrlS = press({ key: 's', ctrlKey: true })
    const ctrlEnter = press({ key: 'Enter', metaKey: true })
    onkey(ctrlS)
    onkey(ctrlEnter)
    expect(ctrlS.defaultPrevented).toBe(true)
    expect(ctrlEnter.defaultPrevented).toBe(true)
    expect(save).not.toHaveBeenCalled()
    expect(run).not.toHaveBeenCalled()
  })

  it('an unrelated Ctrl key is left alone', () => {
    const ed = mount()
    ed.startNew({})
    const save = vi.fn()
    const onkey = editorKeys(ed, { save })
    const copy = press({ key: 'c', ctrlKey: true })
    const plainS = press({ key: 's' })
    const release = holdLayer()
    const copyUnderDialog = press({ key: 'c', metaKey: true })
    onkey(copy)
    onkey(plainS)
    onkey(copyUnderDialog)
    release()
    // no run handler: Ctrl+Enter is nothing of the editor's
    const ctrlEnter = press({ key: 'Enter', ctrlKey: true })
    onkey(ctrlEnter)
    for (const e of [copy, plainS, copyUnderDialog, ctrlEnter])
      expect(e.defaultPrevented).toBe(false)
    expect(save).not.toHaveBeenCalled()
  })
})

it('a tab close over a broken JSON draft raises no toast', () => {
  const shell = mount()
  shell.load({ text: 'a' })
  flushSync()
  // as the JSON editor does: its flusher applies the draft it holds
  shell.registerFlush(({ quiet } = {}) =>
    shell.applyJson('{ broken', { quiet }),
  )
  vi.mocked(notify.error).mockClear()
  const event = new Event('beforeunload', { cancelable: true })
  window.dispatchEvent(event)
  expect(event.defaultPrevented).toBe(true)
  expect(notify.error).not.toHaveBeenCalled()
})
