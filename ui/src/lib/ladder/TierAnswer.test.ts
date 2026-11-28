import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from '@testing-library/svelte'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import TierAnswer from './TierAnswer.svelte'
import { ApiError } from '../apiErrors'
import type { Rung } from '../preferences'
import { api, resetApi } from '../test/apiMock'

// Download now on a tier that downloads first (#1781 stage B)

vi.mock('../api', async () => (await import('../test/apiMock')).apiModule())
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

beforeEach(resetApi)
afterEach(cleanup)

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
