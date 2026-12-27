import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { notify, OFFLINE_ACTION_REMEDY, UNDO_MS, useQueue } from './toast'
import { ApiError, NetworkError } from './apiErrors'
import { copyText } from './clipboard'

type Shown = {
  id: string
  kind: string
  title: string
  subtitle?: string
  action?: { label: string; onClick: (e?: unknown) => void }
}
// Carbon's queue: `update` says whether it had the toast
let shown: Shown[] = []
const queue = {
  add: (toast: object) => {
    shown.push(toast as Shown)
    return (toast as Shown).id
  },
  update: (id: string, patch: object) => {
    const at = shown.findIndex((toast) => toast.id === id)
    if (at >= 0) shown[at] = { ...shown[at], ...patch }
    return at >= 0
  },
  remove: (id: string) => {
    const before = shown.length
    shown = shown.filter((toast) => toast.id !== id)
    return shown.length < before
  },
}
vi.mock('./clipboard', () => ({ copyText: vi.fn() }))

beforeEach(() => {
  vi.resetAllMocks()
  vi.useFakeTimers()
  shown = []
  useQueue(queue as Parameters<typeof useQueue>[0])
})
afterEach(() => vi.useRealTimers())

it('an undo toast carries the way back for eight seconds', () => {
  const back = vi.fn()
  notify.undo('Dropped Shot 3', back, 'undo-1')
  expect(shown).toHaveLength(1)
  expect(shown[0]).toMatchObject({ title: 'Dropped Shot 3', id: 'undo-1' })
  expect(shown[0].action!.label).toBe('Undo')
  shown[0].action!.onClick()
  expect(back).toHaveBeenCalledOnce()
  expect(UNDO_MS).toBe(8000)
  vi.advanceTimersByTime(UNDO_MS - 1)
  expect(shown).toHaveLength(1)
  vi.advanceTimersByTime(1)
  expect(shown).toHaveLength(0)
})

it('an error stays until dismissed', () => {
  notify.error('no', 'id-1')
  vi.advanceTimersByTime(60 * 60_000)
  expect(shown).toMatchObject([{ kind: 'error', title: 'no', id: 'id-1' }])
  notify.dismiss('id-1')
  expect(shown).toHaveLength(0)
})

it('an id replaces its last toast, and starts its time again', () => {
  notify.undo('Dropped 1', vi.fn(), 'u')
  vi.advanceTimersByTime(UNDO_MS - 1)
  notify.undo('Dropped 2', vi.fn(), 'u')
  expect(shown.map((toast) => toast.title)).toEqual(['Dropped 2'])
  vi.advanceTimersByTime(UNDO_MS - 1)
  expect(shown).toHaveLength(1)
})

describe('a failure toast', () => {
  const copy = vi.mocked(copyText)
  const press = () => {
    const event = { preventDefault: vi.fn() }
    shown.at(-1)!.action!.onClick(event)
    return event
  }
  const failing = () =>
    notify.failure(
      'delete x',
      new ApiError('boom\nTraceback (most recent call last): x', 500),
    )

  it('says what failed, why, and what to do, and stays', () => {
    failing()
    expect(shown[0].title).toBe("Couldn't delete x: The server hit an error")
    expect(shown[0].subtitle).toBe('Try again. The server log has the detail.')
    expect(shown[0].action!.label).toBe('Copy details')
    vi.advanceTimersByTime(60 * 60_000)
    expect(shown).toHaveLength(1)
  })

  it('offers Copy details only when there is a detail', () => {
    notify.failure('delete x', new ApiError('', 500))
    expect(shown[0].action).toBeUndefined()
  })

  it('an offline action is told to try again, not that it reloads', () => {
    notify.failure('delete x', new NetworkError('Failed to fetch'))
    expect(shown[0].title).toBe("Couldn't delete x: Can't reach the server")
    expect(shown[0].subtitle).toBe(OFFLINE_ACTION_REMEDY)
    expect(shown[0].subtitle).not.toContain('reloads')
  })

  it('Copy details keeps the toast and copies the detail', async () => {
    copy.mockResolvedValue(true)
    failing()
    const event = press()
    expect(event.preventDefault).toHaveBeenCalled()
    expect(copy).toHaveBeenCalledWith(
      'boom\nTraceback (most recent call last): x',
    )
    await vi.waitFor(() => expect(shown[1]?.title).toBe('Copied'))
    expect(shown[0].kind).toBe('error')
  })

  it("a caller's lines ride in Copy details after the error's own", () => {
    copy.mockResolvedValue(true)
    notify.failure(
      'delete 2 of 5 files',
      new ApiError('busy\nmore', 409),
      undefined,
      'a.png: busy\nb.png: busy',
    )
    expect(shown[0].title).toBe("Couldn't delete 2 of 5 files: busy")
    press()
    expect(copy).toHaveBeenCalledWith('busy\nmore\na.png: busy\nb.png: busy')
    notify.failure('delete 1 of 2 files', new ApiError('', 500), undefined, 'a')
    expect(shown.at(-1)!.action!.label).toBe('Copy details')
  })

  it('a copy that fails puts the detail in the same toast', async () => {
    copy.mockResolvedValue(false)
    failing()
    press()
    await vi.waitFor(() =>
      expect(shown[0].subtitle).toContain(
        'boom\nTraceback (most recent call last): x',
      ),
    )
    expect(shown).toHaveLength(1)
  })
})

describe('copyText', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('falls back to the textarea where there is no clipboard API', async () => {
    const real =
      await vi.importActual<typeof import('./clipboard')>('./clipboard')
    vi.stubGlobal('navigator', { clipboard: undefined })
    const exec = vi.fn(() => true)
    document.execCommand = exec
    expect(await real.copyText('hello')).toBe(true)
    expect(exec).toHaveBeenCalledWith('copy')
  })

  it('falls back when the clipboard API refuses', async () => {
    const real =
      await vi.importActual<typeof import('./clipboard')>('./clipboard')
    const writeText = vi.fn(() => Promise.reject(new Error('denied')))
    vi.stubGlobal('navigator', { clipboard: { writeText } })
    document.execCommand = vi.fn(() => false)
    expect(await real.copyText('hello')).toBe(false)
    expect(writeText).toHaveBeenCalledWith('hello')
  })
})
