import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from '@testing-library/svelte'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import TierAnswer from './TierAnswer.svelte'
import { resetPrefetchMemory } from './prefetchMemory'
import { ApiError } from '../apiErrors'
import type { Rung } from '../preferences'
import { api, resetApi } from '../test/apiMock'
import { feed } from '../test/feedMock'

// Download now on a tier that downloads first (#1781 stage B)

vi.mock('../api', async () => (await import('../test/apiMock')).apiModule())
vi.mock('../changes.svelte', async () => ({
  changes: (await import('../test/feedMock')).feed.changes,
}))
vi.mock('../toast', () => ({ notify: { failure: vi.fn(), success: vi.fn() } }))

const rung = (over: Partial<Rung> = {}): Rung => ({
  tier: 'best',
  target: 'models/flux-dev',
  skipped: [],
  error: null,
  notes: ['will download 4.0 GB'],
  ...over,
})
const props = (r: Rung | undefined, over = {}) => ({
  tier: 'best',
  isDefault: false,
  rung: r,
  names: ['models/flux-dev'],
  ...over,
})
const button = () => screen.queryByRole('button', { name: 'Download now' })
const entry = (over = {}) => ({
  repo: 'org/model',
  gb: 4,
  gated: false,
  access_blocked: null,
  ...over,
})
const started = {
  id: 'd1',
  repo_id: 'org/model',
  status: 'downloading',
  downloaded: 0,
  total: 4 * 1024 ** 3,
  error: null,
  finished_at: null,
  started_at: 1,
  cancel_requested: false,
}

beforeEach(() => {
  resetApi()
  sessionStorage.clear()
  resetPrefetchMemory()
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

// Press Download now with the downloads list answering `listed`, and let the
// 2 s follow read it once
async function followed(...listed: object[]) {
  vi.useFakeTimers()
  api.prefetch.mockResolvedValue({ started: [started], skipped: [] })
  api.listDownloads.mockResolvedValue({ downloads: listed })
  const view = render(TierAnswer, props(rung()))
  await fireEvent.click(button()!)
  await vi.advanceTimersByTimeAsync(2100)
  return view
}
const downloadingLink = () =>
  screen.queryByRole('link', { name: 'downloading…' })

it('a tier that downloads first offers Download now', () => {
  render(TierAnswer, props(rung()))
  expect(screen.getByText('downloads 4.0 GB before its first job')).toBeTruthy()
  expect(button()).toBeTruthy()
})

it('a ready tier and a refused tier offer none', () => {
  render(TierAnswer, props(rung({ notes: [] })))
  expect(screen.getByText('ready')).toBeTruthy()
  expect(button()).toBeNull()
  cleanup()
  render(
    TierAnswer,
    props(
      rung({
        target: null,
        error: 'no target fits',
        skipped: [{ workflow: 'models/flux-dev', reason: 'cuda-only' }],
      }),
    ),
  )
  expect(screen.getByText('Nothing fits this machine')).toBeTruthy()
  expect(button()).toBeNull()
})

it('one click posts the target, its arguments and the tier, then reads downloading…', async () => {
  api.prefetch.mockResolvedValue({ started: [started], skipped: [] })
  render(
    TierAnswer,
    props(rung(), { targetArguments: { num_inference_steps: 8 } }),
  )
  await fireEvent.click(button()!)
  const link = await screen.findByRole('link', { name: 'downloading…' })
  expect(link.getAttribute('href')).toBe('#/server/activity')
  expect(api.prefetch).toHaveBeenCalledTimes(1)
  expect(api.prefetch).toHaveBeenCalledWith({
    workflow_path: 'models/flux-dev',
    arguments: { num_inference_steps: 8 },
    tier: 'best',
  })
  expect(button()).toBeNull()
})

it('a target with no arguments sends none', async () => {
  api.prefetch.mockResolvedValue({ started: [started], skipped: [] })
  render(TierAnswer, props(rung({ tier: 'draft' }), { tier: 'draft' }))
  await fireEvent.click(button()!)
  await waitFor(() =>
    expect(api.prefetch).toHaveBeenCalledWith({
      workflow_path: 'models/flux-dev',
      tier: 'draft',
    }),
  )
})

it('a gated skip names the repo and links its license page', async () => {
  api.prefetch.mockResolvedValue({
    started: [],
    skipped: [
      {
        entry: entry({ repo: 'org/model', access_blocked: true }),
        reason: 'gated, no access',
        license_url: 'https://huggingface.co/org/model',
      },
    ],
  })
  render(TierAnswer, props(rung()))
  await fireEvent.click(button()!)
  const link = await screen.findByRole('link', {
    name: 'gated, no access to org/model: accept its license',
  })
  expect(link.getAttribute('href')).toBe('https://huggingface.co/org/model')
})

it('a URL skip says its first job fetches it', async () => {
  api.prefetch.mockResolvedValue({
    started: [started],
    skipped: [
      {
        entry: entry({ repo: null, url: 'https://example.com/a.safetensors' }),
        reason: 'fetched on first run',
      },
    ],
  })
  render(TierAnswer, props(rung()))
  await fireEvent.click(button()!)
  await screen.findByText('1 checkpoint URL is fetched by its first job')
  expect(screen.getByRole('link', { name: 'downloading…' })).toBeTruthy()
})

it('a 400 shows the validation message and the button comes back', async () => {
  api.prefetch.mockRejectedValue(
    new ApiError("Variable 'width' must be a multiple of 16", 400),
  )
  render(TierAnswer, props(rung()))
  await fireEvent.click(button()!)
  await screen.findByText(/Variable 'width' must be a multiple of 16/)
  await waitFor(() =>
    expect((button() as HTMLButtonElement).disabled).toBe(false),
  )
})

it('the re-check after the downloads reads ready', async () => {
  api.prefetch.mockResolvedValue({ started: [started], skipped: [] })
  const view = render(TierAnswer, props(rung()))
  await fireEvent.click(button()!)
  await screen.findByRole('link', { name: 'downloading…' })
  await view.rerender(props(rung({ notes: [] })))
  expect(screen.getByText('ready')).toBeTruthy()
  expect(screen.queryByText('downloading…')).toBeNull()
})

// What the followed download ends as (#1832)

it('a failed download is named and the button comes back', async () => {
  const view = await followed({
    ...started,
    status: 'failed',
    error: 'disk full',
  })
  expect(screen.getByText('download failed: disk full')).toBeTruthy()
  expect(screen.getByText('downloads 4.0 GB before its first job')).toBeTruthy()
  expect(downloadingLink()).toBeNull()
  expect(button()).toBeTruthy()
  expect(view.container.querySelector('[data-tone="bad"]')).toBeTruthy()
  // nothing is in flight, so nothing keeps polling
  await vi.advanceTimersByTimeAsync(10_000)
  expect(api.listDownloads).toHaveBeenCalledTimes(1)
})

it('a cancelled download says so and offers the button', async () => {
  await followed({ ...started, status: 'cancelled' })
  expect(screen.getByText('download cancelled')).toBeTruthy()
  expect(downloadingLink()).toBeNull()
  expect(button()).toBeTruthy()
})

it('a download still running reads downloading… and keeps polling', async () => {
  await followed(started)
  await vi.advanceTimersByTimeAsync(2100)
  expect(api.listDownloads).toHaveBeenCalledTimes(2)
  expect(downloadingLink()).toBeTruthy()
  expect(button()).toBeNull()
})

it('a download the server no longer lists offers the button, no failure', async () => {
  await followed()
  expect(button()).toBeTruthy()
  expect(downloadingLink()).toBeNull()
  expect(screen.queryByText(/download (failed|cancelled)/)).toBeNull()
})

// Every started download completed: the card asks for the preference to be
// read again, and what that read says decides (#1899)

const urlSkip = {
  entry: entry({ repo: null, url: 'https://example.com/a.safetensors' }),
  reason: 'fetched on first run',
}
const checking = () => screen.queryByText('checking…')

it('a completed download asks for the re-check and reads checking… until it lands', async () => {
  const onrecheck = vi.fn()
  vi.useFakeTimers()
  api.prefetch.mockResolvedValue({ started: [started], skipped: [] })
  api.listDownloads.mockResolvedValue({
    downloads: [{ ...started, status: 'completed' }],
  })
  const view = render(TierAnswer, props(rung(), { onrecheck }))
  await fireEvent.click(button()!)
  expect(onrecheck).not.toHaveBeenCalled()
  await vi.advanceTimersByTimeAsync(2100)
  expect(checking()).toBeTruthy()
  expect(downloadingLink()).toBeNull()
  expect(button()).toBeNull()
  expect(onrecheck).toHaveBeenCalledTimes(1)
  // nothing is in flight, so nothing keeps polling or asking
  await vi.advanceTimersByTimeAsync(10_000)
  expect(api.listDownloads).toHaveBeenCalledTimes(1)
  expect(onrecheck).toHaveBeenCalledTimes(1)
  await view.rerender(props(rung({ notes: [] }), { onrecheck }))
  expect(screen.getByText('ready')).toBeTruthy()
  expect(checking()).toBeNull()
})

it('completed downloads and a pick still not ready: the skips say why, and the button is back', async () => {
  const onrecheck = vi.fn()
  vi.useFakeTimers()
  api.prefetch.mockResolvedValue({ started: [started], skipped: [urlSkip] })
  api.listDownloads.mockResolvedValue({
    downloads: [{ ...started, status: 'completed' }],
  })
  const view = render(TierAnswer, props(rung(), { onrecheck }))
  await fireEvent.click(button()!)
  await vi.advanceTimersByTimeAsync(2100)
  expect(checking()).toBeTruthy()
  // the read made after the downloads still says it downloads first
  await view.rerender(props(rung(), { onrecheck }))
  expect(checking()).toBeNull()
  expect(downloadingLink()).toBeNull()
  expect(
    screen.getByText('1 checkpoint URL is fetched by its first job'),
  ).toBeTruthy()
  expect(screen.getByText('downloads 4.0 GB before its first job')).toBeTruthy()
  expect(button()).toBeTruthy()
  expect(screen.queryByText(/download (failed|cancelled)/)).toBeNull()
  expect(onrecheck).toHaveBeenCalledTimes(1)
  // and the button asks again
  api.prefetch.mockResolvedValue({
    started: [{ ...started, id: 'd2' }],
    skipped: [urlSkip],
  })
  await fireEvent.click(button()!)
  await vi.advanceTimersByTimeAsync(0)
  expect(api.prefetch).toHaveBeenCalledTimes(2)
  expect(downloadingLink()).toBeTruthy()
})

it('a reload with every download long completed does not stay on downloading…', async () => {
  vi.useFakeTimers()
  api.prefetch.mockResolvedValue({ started: [started], skipped: [urlSkip] })
  api.listDownloads.mockResolvedValue({
    downloads: [{ ...started, status: 'completed' }],
  })
  render(TierAnswer, props(rung()))
  await fireEvent.click(button()!)
  await vi.advanceTimersByTimeAsync(0)
  cleanup()
  resetPrefetchMemory() // a reload: only the tab's storage is left
  const onrecheck = vi.fn()
  const view = render(TierAnswer, props(rung(), { onrecheck }))
  await vi.advanceTimersByTimeAsync(2100)
  expect(onrecheck).toHaveBeenCalledTimes(1)
  await view.rerender(props(rung(), { onrecheck }))
  expect(downloadingLink()).toBeNull()
  expect(button()).toBeTruthy()
})

it('a models change reads the list again without waiting for the poll', async () => {
  api.prefetch.mockResolvedValue({ started: [started], skipped: [] })
  api.listDownloads.mockResolvedValue({
    downloads: [{ ...started, status: 'failed', error: 'disk full' }],
  })
  render(TierAnswer, props(rung()))
  await fireEvent.click(button()!)
  await screen.findByRole('link', { name: 'downloading…' })
  feed.move('default', 'models')
  await screen.findByText('download failed: disk full')
})

it('a second click after a failure posts again and follows the new one', async () => {
  await followed({ ...started, status: 'failed', error: 'disk full' })
  api.prefetch.mockResolvedValue({
    started: [{ ...started, id: 'd2' }],
    skipped: [],
  })
  await fireEvent.click(button()!)
  await vi.advanceTimersByTimeAsync(0)
  expect(api.prefetch).toHaveBeenCalledTimes(2)
  // the list read for the first answer says nothing about d2
  expect(downloadingLink()).toBeTruthy()
  expect(button()).toBeNull()
  expect(screen.queryByText(/download failed/)).toBeNull()
  api.listDownloads.mockResolvedValue({
    downloads: [{ ...started, id: 'd2', status: 'cancelled' }],
  })
  await vi.advanceTimersByTimeAsync(2100)
  expect(screen.getByText('download cancelled')).toBeTruthy()
})

// A card rebuilt while its downloads run: the editor opening and closing,
// or a reload of the tab, must not offer Download now again

it('a rebuilt card still reads downloading… and asks for no second download', async () => {
  vi.useFakeTimers()
  api.prefetch.mockResolvedValue({ started: [started], skipped: [] })
  api.listDownloads.mockResolvedValue({ downloads: [started] })
  render(TierAnswer, props(rung()))
  await fireEvent.click(button()!)
  await vi.advanceTimersByTimeAsync(0)
  cleanup()
  render(TierAnswer, props(rung()))
  expect(downloadingLink()).toBeTruthy()
  expect(button()).toBeNull()
  // and it keeps following the same download
  await vi.advanceTimersByTimeAsync(2100)
  expect(api.listDownloads).toHaveBeenCalled()
  expect(api.prefetch).toHaveBeenCalledTimes(1)
})

it('a reload of the tab still follows the download, and names how it ended', async () => {
  vi.useFakeTimers()
  api.prefetch.mockResolvedValue({ started: [started], skipped: [] })
  render(TierAnswer, props(rung()))
  await fireEvent.click(button()!)
  await vi.advanceTimersByTimeAsync(0)
  cleanup()
  resetPrefetchMemory() // a reload: only the tab's storage is left
  api.listDownloads.mockResolvedValue({
    downloads: [{ ...started, status: 'failed', error: 'disk full' }],
  })
  render(TierAnswer, props(rung()))
  expect(downloadingLink()).toBeTruthy()
  await vi.advanceTimersByTimeAsync(2100)
  expect(screen.getByText('download failed: disk full')).toBeTruthy()
  expect(button()).toBeTruthy()
})

it('another target in the same tier is not taken for the downloading one', async () => {
  api.prefetch.mockResolvedValue({ started: [started], skipped: [] })
  render(TierAnswer, props(rung()))
  await fireEvent.click(button()!)
  await screen.findByRole('link', { name: 'downloading…' })
  cleanup()
  render(
    TierAnswer,
    props(rung({ target: 'models/flux-krea' }), {
      names: ['models/flux-krea'],
    }),
  )
  expect(downloadingLink()).toBeNull()
  expect(button()).toBeTruthy()
})

// A ladder may name one workflow on two tiers, or twice with other
// arguments: each is its own download (#1899)
it('the same target on another tier, or with other arguments, is not taken for the downloading one', async () => {
  api.prefetch.mockResolvedValue({ started: [started], skipped: [] })
  const args = { targetArguments: { num_inference_steps: 28 } }
  render(TierAnswer, props(rung(), args))
  await fireEvent.click(button()!)
  await screen.findByRole('link', { name: 'downloading…' })
  cleanup()
  render(TierAnswer, props(rung({ tier: 'draft' }), { ...args, tier: 'draft' }))
  expect(downloadingLink()).toBeNull()
  expect(button()).toBeTruthy()
  cleanup()
  render(
    TierAnswer,
    props(rung(), { targetArguments: { num_inference_steps: 8 } }),
  )
  expect(downloadingLink()).toBeNull()
  expect(button()).toBeTruthy()
  cleanup()
  // the card that asked still has its answer
  render(TierAnswer, props(rung(), args))
  expect(downloadingLink()).toBeTruthy()
})

it('a pick that turns ready forgets its download, so a later delete starts over', async () => {
  api.prefetch.mockResolvedValue({ started: [started], skipped: [] })
  const view = render(TierAnswer, props(rung()))
  await fireEvent.click(button()!)
  await screen.findByRole('link', { name: 'downloading…' })
  await view.rerender(props(rung({ notes: [] })))
  expect(screen.getByText('ready')).toBeTruthy()
  cleanup()
  // the model was deleted: the read says it downloads first again
  render(TierAnswer, props(rung()))
  expect(downloadingLink()).toBeNull()
  expect(button()).toBeTruthy()
})

it('the download size is a statement, not a link to another page', () => {
  render(TierAnswer, props(rung()))
  const line = screen.getByText('downloads 4.0 GB before its first job')
  expect(line.closest('a')).toBeNull()
})

// Was "offers no button" (#1832): a skip the user can clear (a license to
// accept, a repo since published) left the card with nothing to press (#1899)
it('an answer that started nothing says why, and still offers the button', async () => {
  api.prefetch.mockResolvedValue({
    started: [],
    skipped: [
      {
        entry: entry({ repo: null, url: 'https://example.com/a.gguf' }),
        reason: 'fetched on first run',
      },
    ],
  })
  render(TierAnswer, props(rung()))
  await fireEvent.click(button()!)
  await screen.findByText('nothing could be downloaded ahead:')
  expect(
    screen.getByText('1 checkpoint URL is fetched by its first job'),
  ).toBeTruthy()
  expect(downloadingLink()).toBeNull()
  await waitFor(() =>
    expect((button() as HTMLButtonElement).disabled).toBe(false),
  )
  await fireEvent.click(button()!)
  await waitFor(() => expect(api.prefetch).toHaveBeenCalledTimes(2))
})

it('an answer that started nothing and skipped nothing says nothing was left', async () => {
  api.prefetch.mockResolvedValue({ started: [], skipped: [] })
  render(TierAnswer, props(rung()))
  await fireEvent.click(button()!)
  await screen.findByText('nothing was left to download')
  expect(button()).toBeNull()
})
