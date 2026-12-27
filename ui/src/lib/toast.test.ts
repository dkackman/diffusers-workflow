import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { notify, OFFLINE_ACTION_REMEDY, UNDO_MS } from './toast'
import { ApiError, NetworkError } from './apiErrors'
import { copyText } from './clipboard'

type Options = {
  id?: string | number
  duration?: number
  description?: string
  action?: { label: string; onClick: (e?: unknown) => void }
}
type Shown = Options & { kind: string; title: string }
// svelte-sonner's store, less the drawing: an id replaces its last toast,
// and a toast leaves when its time is up
const world = vi.hoisted(() => ({
  shown: [] as Shown[],
  timers: new Map<string | number, ReturnType<typeof setTimeout>>(),
  next: 0,
}))
vi.mock('svelte-sonner', () => {
  const dismiss = (id: string | number) => {
    world.shown = world.shown.filter((toast) => toast.id !== id)
  }
  const show =
    (kind: string) =>
    (title: string, options: Options = {}) => {
      const id = options.id ?? ++world.next
      const toast = { ...options, id, kind, title }
      const at = world.shown.findIndex((each) => each.id === id)
      if (at < 0) world.shown.push(toast)
      else world.shown[at] = toast
      clearTimeout(world.timers.get(id))
      const { duration = 4000 } = options
      if (Number.isFinite(duration))
        world.timers.set(
          id,
          setTimeout(() => dismiss(id), duration),
        )
      return id
    }
  return {
    toast: {
      success: show('success'),
      error: show('error'),
      info: show('info'),
      dismiss,
    },
  }
})
vi.mock('./clipboard', () => ({ copyText: vi.fn() }))

beforeEach(() => {
  vi.resetAllMocks()
  vi.useFakeTimers()
  world.shown = []
})
afterEach(() => vi.useRealTimers())

it('an undo toast carries the way back for eight seconds', () => {
  const back = vi.fn()
  notify.undo('Dropped Shot 3', back, 'undo-1')
  expect(world.shown).toHaveLength(1)
  expect(world.shown[0]).toMatchObject({
    title: 'Dropped Shot 3',
    id: 'undo-1',
  })
  expect(world.shown[0].action!.label).toBe('Undo')
  world.shown[0].action!.onClick()
  expect(back).toHaveBeenCalledOnce()
  expect(UNDO_MS).toBe(8000)
  vi.advanceTimersByTime(UNDO_MS - 1)
  expect(world.shown).toHaveLength(1)
  vi.advanceTimersByTime(1)
  expect(world.shown).toHaveLength(0)
})

it('an error stays until dismissed', () => {
  notify.error('no', 'id-1')
  vi.advanceTimersByTime(60 * 60_000)
  expect(world.shown).toMatchObject([
    { kind: 'error', title: 'no', id: 'id-1' },
  ])
  notify.dismiss('id-1')
  expect(world.shown).toHaveLength(0)
})

it('an id replaces its last toast, and starts its time again', () => {
  notify.undo('Dropped 1', vi.fn(), 'u')
  vi.advanceTimersByTime(UNDO_MS - 1)
  notify.undo('Dropped 2', vi.fn(), 'u')
  expect(world.shown.map((toast) => toast.title)).toEqual(['Dropped 2'])
  vi.advanceTimersByTime(UNDO_MS - 1)
  expect(world.shown).toHaveLength(1)
})

describe('a failure toast', () => {
  const copy = vi.mocked(copyText)
  const press = () => {
    const event = { preventDefault: vi.fn() }
    world.shown.at(-1)!.action!.onClick(event)
    return event
  }
  const failing = () =>
    notify.failure(
      'delete x',
      new ApiError('boom\nTraceback (most recent call last): x', 500),
    )

  it('says what failed, why, and what to do, and stays', () => {
    failing()
    expect(world.shown[0].title).toBe(
      "Couldn't delete x: The server hit an error",
    )
    expect(world.shown[0].description).toBe(
      'Try again. The server log has the detail.',
    )
    expect(world.shown[0].action!.label).toBe('Copy details')
    vi.advanceTimersByTime(60 * 60_000)
    expect(world.shown).toHaveLength(1)
  })

  it('offers Copy details only when there is a detail', () => {
    notify.failure('delete x', new ApiError('', 500))
    expect(world.shown[0].action).toBeUndefined()
  })

  it('an offline action is told to try again, not that it reloads', () => {
    notify.failure('delete x', new NetworkError('Failed to fetch'))
    expect(world.shown[0].title).toBe(
      "Couldn't delete x: Can't reach the server",
    )
    expect(world.shown[0].description).toBe(OFFLINE_ACTION_REMEDY)
    expect(world.shown[0].description).not.toContain('reloads')
  })

  it('Copy details keeps the toast and copies the detail', async () => {
    copy.mockResolvedValue(true)
    failing()
    const event = press()
    expect(event.preventDefault).toHaveBeenCalled()
    expect(copy).toHaveBeenCalledWith(
      'boom\nTraceback (most recent call last): x',
    )
    await vi.waitFor(() => expect(world.shown[1]?.title).toBe('Copied'))
    expect(world.shown[0].kind).toBe('error')
  })

  it("a caller's lines ride in Copy details after the error's own", () => {
    copy.mockResolvedValue(true)
    notify.failure(
      'delete 2 of 5 files',
      new ApiError('busy\nmore', 409),
      undefined,
      'a.png: busy\nb.png: busy',
    )
    expect(world.shown[0].title).toBe("Couldn't delete 2 of 5 files: busy")
    press()
    expect(copy).toHaveBeenCalledWith('busy\nmore\na.png: busy\nb.png: busy')
    notify.failure('delete 1 of 2 files', new ApiError('', 500), undefined, 'a')
    expect(world.shown.at(-1)!.action!.label).toBe('Copy details')
  })

  it('a copy that fails puts the detail in the same toast', async () => {
    copy.mockResolvedValue(false)
    failing()
    press()
    await vi.waitFor(() =>
      expect(world.shown[0].description).toContain(
        'boom\nTraceback (most recent call last): x',
      ),
    )
    expect(world.shown).toHaveLength(1)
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
