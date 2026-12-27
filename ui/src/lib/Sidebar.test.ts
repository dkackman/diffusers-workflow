import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from '@testing-library/svelte'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import Sidebar from './Sidebar.svelte'
import { setHashQuery } from './router.svelte'
import { invalidateWorkspaces, workspace } from './workspace.svelte'
import { api } from './test/apiMock'
import { feed } from './test/feedMock'
import { quiet, useQuietClock } from './test/quiet'

useQuietClock()

vi.mock('./api', async () => (await import('./test/apiMock')).apiModule())
api.listWorkspaces.mockImplementation(() =>
  Promise.resolve({
    workspace_root: '/ws',
    default: 'default',
    workspaces: [
      { name: 'default', default: true, usage: { files: 2, bytes: 2048 } },
      { name: 'studio', default: false },
    ],
  }),
)
vi.mock('./changes.svelte', async () => ({
  changes: (await import('./test/feedMock')).feed.changes,
}))
vi.mock('./toast', () => ({ notify: { error: vi.fn(), success: vi.fn() } }))

beforeEach(() => {
  localStorage.clear()
  api.createWorkspace.mockReset()
  // The one router instance the component imported parsed the hash at load;
  // drive it the way the browser does rather than resetting modules, which
  // would hand the component a second Svelte runtime. jsdom fires its own
  // hashchange later, which reparses the same hash
  location.hash = '#/ws/studio/gallery'
  window.dispatchEvent(new HashChangeEvent('hashchange'))
  // The listing is module state: drop the cached promise and the fields it
  // filled, so every case really waits on the mocked listing rather than
  // reading what the last one left
  invalidateWorkspaces()
  workspace.names = undefined
  workspace.root = null
  workspace.listed = false
  workspace.usage = {}
})
afterEach(cleanup)

it('lists workspaces, expands the current one and marks its section', async () => {
  render(Sidebar, { open: true })
  // 'studio' is the route's and renders before the listing lands; 'default'
  // only the listing can supply
  await waitFor(() => expect(screen.getByText('default')).toBeTruthy())
  const gallery = screen.getByRole('link', { name: /gallery/i })
  expect(gallery.getAttribute('href')).toBe('#/ws/studio/gallery')
  expect(gallery.getAttribute('aria-current')).toBe('page')
  // the other workspace is collapsed: its sections are not rendered
  expect(screen.getAllByRole('link', { name: /workflows/i })).toHaveLength(1)
  // usage shows beside a workspace the server measured
  expect(screen.getByText('2 KB')).toBeTruthy()
})

it('a shut workspace links to the same section', async () => {
  render(Sidebar, { open: true })
  await waitFor(() => expect(screen.getByText('default')).toBeTruthy())
  // the route is studio's gallery, so default's row opens default's gallery;
  // the link's accessible name carries its usage figure too
  expect(
    screen.getByRole('link', { name: /^default/ }).getAttribute('href'),
  ).toBe('#/ws/default/gallery')
})

it('shared and server groups link to their sections', async () => {
  render(Sidebar, { open: true })
  expect(
    screen.getByRole('link', { name: /prompts/i }).getAttribute('href'),
  ).toBe('#/shared/prompts')
  expect(
    screen.getByRole('link', { name: /examples/i }).getAttribute('href'),
  ).toBe('#/shared/examples')
  expect(
    screen.getByRole('link', { name: /models/i }).getAttribute('href'),
  ).toBe('#/server/models')
  expect(
    screen.getByRole('link', { name: /activity/i }).getAttribute('href'),
  ).toBe('#/server/activity')
})

it('the server rows run Activity, Models, Connect, System', () => {
  render(Sidebar, { open: true })
  const group = screen.getByRole('group', { name: 'server' })
  expect(
    [...group.querySelectorAll('a')].map((a) => a.textContent?.trim()),
  ).toEqual(['Activity', 'Models', 'Connect', 'System'])
})

it('a Models tab keeps the Models row current', () => {
  location.hash = '#/server/models/downloaded'
  window.dispatchEvent(new HashChangeEvent('hashchange'))
  render(Sidebar, { open: true })
  expect(
    screen.getByRole('link', { name: /models/i }).getAttribute('aria-current'),
  ).toBe('page')
})

it('the server group has no schema row', async () => {
  render(Sidebar, { open: true })
  const nav = screen.getByRole('navigation')
  expect(nav.querySelector('a[href="#/server/schema"]')).toBeNull()
})

it('new opens the form in its place, and closing it brings new back empty', async () => {
  render(Sidebar, { open: true })
  await waitFor(() => expect(screen.getByText('default')).toBeTruthy())
  await fireEvent.click(screen.getByRole('button', { name: 'new workspace' }))
  expect(screen.queryByRole('button', { name: 'new workspace' })).toBeNull()
  const input = screen.getByPlaceholderText('name')
  await fireEvent.input(input, { target: { value: 'assets' } })
  await fireEvent.keyDown(input, { key: 'Enter' })
  await waitFor(() => expect(screen.getByText(/reserved/)).toBeTruthy())
  await fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
  expect(screen.queryByPlaceholderText('name')).toBeNull()
  // a reopened form starts over: no draft, no old refusal
  await fireEvent.click(screen.getByRole('button', { name: 'new workspace' }))
  expect((screen.getByPlaceholderText('name') as HTMLInputElement).value).toBe(
    '',
  )
  expect(screen.queryByText(/reserved/)).toBeNull()
})

it('+ new creates and lands on the new overview', async () => {
  api.createWorkspace.mockResolvedValue({ name: 'fresh' })
  render(Sidebar, { open: true })
  await waitFor(() => expect(screen.getByText('default')).toBeTruthy())
  await fireEvent.click(screen.getByRole('button', { name: /new workspace/i }))
  const input = screen.getByPlaceholderText('name')
  await fireEvent.input(input, { target: { value: 'fresh' } })
  await fireEvent.keyDown(input, { key: 'Enter' })
  await waitFor(() => expect(location.hash).toBe('#/ws/fresh/overview'))
  // the form closed: new is back
  await waitFor(() =>
    expect(screen.getByRole('button', { name: 'new workspace' })).toBeTruthy(),
  )
})

it('no workspace root says why there is no new', async () => {
  api.listWorkspaces.mockResolvedValueOnce({
    workspace_root: null as unknown as string,
    default: 'default',
    workspaces: [{ name: 'default', default: true }],
  })
  render(Sidebar, { open: true })
  const why = await screen.findByText('New workspaces need a workspace folder')
  expect(why.getAttribute('title')).toBe(
    'Start the server with --workspace <folder> to add workspaces.',
  )
  expect(screen.queryByRole('button', { name: 'new workspace' })).toBeNull()
})

it('a failed listing does not claim there is no workspace folder', async () => {
  api.listWorkspaces.mockRejectedValueOnce(new Error('down'))
  render(Sidebar, { open: true })
  await waitFor(() => expect(screen.getByText('default')).toBeTruthy())
  expect(workspace.listed).toBe(false)
  expect(
    screen.queryByText('New workspaces need a workspace folder'),
  ).toBeNull()
})

it('shutting the nav keeps a typed workspace name', async () => {
  const view = render(Sidebar, { open: true })
  await fireEvent.click(
    await screen.findByRole('button', { name: 'new workspace' }),
  )
  await fireEvent.input(screen.getByPlaceholderText('name'), {
    target: { value: 'half-typed' },
  })
  await view.rerender({ open: false })
  expect(document.querySelector('nav')).not.toBeVisible()
  await view.rerender({ open: true })
  expect((screen.getByPlaceholderText('name') as HTMLInputElement).value).toBe(
    'half-typed',
  )
})

it('a server with a workspace root offers new, not the reason', async () => {
  render(Sidebar, { open: true })
  await screen.findByRole('button', { name: 'new workspace' })
  expect(
    screen.queryByText('New workspaces need a workspace folder'),
  ).toBeNull()
})

it('changing workspace opens the new one and shuts the old', async () => {
  render(Sidebar, { open: true })
  await waitFor(() => expect(screen.getByText('default')).toBeTruthy())
  const pages = (name: string) =>
    screen.queryByRole('button', { name: `${name} pages` })
  expect(pages('studio')).toBeTruthy()
  location.hash = '#/ws/default/overview'
  window.dispatchEvent(new HashChangeEvent('hashchange'))
  await waitFor(() => expect(pages('default')).toBeTruthy())
  expect(pages('studio')).toBeNull()
  // the sections of the newly expanded workspace are the ones left once
  // the old block's outro has run
  await waitFor(() =>
    expect(
      screen.getByRole('link', { name: /gallery/i }).getAttribute('href'),
    ).toBe('#/ws/default/gallery'),
  )
})

it('marks the open workspace apart from its siblings', async () => {
  render(Sidebar, { open: true })
  await waitFor(() => expect(screen.getByText('default')).toBeTruthy())
  expect(screen.getByText('Workspaces')).toBeTruthy()
  // one open block holding the name and the sections, the rest shut links
  const open = screen.getByRole('button', { name: 'studio pages' })
  expect(open.getAttribute('aria-expanded')).toBe('true')
  expect(open.textContent).toContain('studio')
  const shut = screen.getByTitle('default')
  expect(shut.tagName).toBe('A')
  // each carries its own identity hue
  const hue = (el: Element) =>
    el.querySelector<HTMLElement>('.dot')!.style.getPropertyValue('--ws-dot')
  expect(hue(open)).toMatch(/^oklch/)
  expect(hue(shut)).not.toBe(hue(open))
})

it('folds a run of same-prefix workspaces into one group row', async () => {
  api.listWorkspaces.mockResolvedValueOnce({
    workspace_root: '/ws',
    default: 'main',
    workspaces: ['regression-a', 'regression-b', 'regression-c', 'main'].map(
      (name) => ({ name, default: name === 'main' }),
    ),
  })
  location.hash = '#/ws/main/overview'
  window.dispatchEvent(new HashChangeEvent('hashchange'))
  render(Sidebar, { open: true })
  const group = await screen.findByRole('button', { name: /^regression/ })
  expect(group.getAttribute('aria-expanded')).toBe('false')
  expect(screen.queryByText('regression-a')).toBeNull()
  await fireEvent.click(group)
  // #1732: a child draws only what its group header does not say; the full
  // name stays in the row for hover and a screen reader
  const name = screen.getByTitle('regression-a')
  expect(name.textContent?.trim()).toBe('regression-a')
  expect(name.querySelector('.bx--visually-hidden')?.textContent).toBe(
    'regression-',
  )
  // the open workspace's own block, inside its group, does the same
  location.hash = '#/ws/regression-b/overview'
  window.dispatchEvent(new HashChangeEvent('hashchange'))
  const open = await screen.findByRole('button', {
    name: 'regression-b pages',
  })
  expect(open.textContent?.trim()).toBe('b')
})

it('a workspace made or deleted elsewhere shows when the workspaces counter moves', async () => {
  render(Sidebar, { open: true })
  await waitFor(() => expect(screen.getByText('default')).toBeTruthy())
  expect(feed.watched(workspace.current)).toContain('workspaces')
  const calls = api.listWorkspaces.mock.calls.length
  api.listWorkspaces.mockImplementationOnce(() =>
    Promise.resolve({
      workspace_root: '/ws',
      default: 'default',
      workspaces: [
        { name: 'default', default: true, usage: { files: 2, bytes: 2048 } },
        { name: 'studio', default: false },
        { name: 'agent-made', default: false },
      ],
    }),
  )
  feed.move(workspace.current, 'workspaces')
  // the cached listing is dropped and read again, once
  await waitFor(() => expect(screen.getByText('agent-made')).toBeTruthy())
  expect(api.listWorkspaces.mock.calls.length).toBe(calls + 1)
  // a shared library moving is not the workspace being used
  feed.move(workspace.current, 'prompts')
  expect(api.listWorkspaces.mock.calls.length).toBe(calls + 1)
})

it('a workspace made elsewhere appears', async () => {
  // Another view read the listing first: the cache holds it
  const { loadWorkspaces } = await import('./workspace.svelte')
  await loadWorkspaces()
  render(Sidebar, { open: true })
  await waitFor(() => expect(screen.getByText('default')).toBeTruthy())
  api.listWorkspaces.mockImplementationOnce(() =>
    Promise.resolve({
      workspace_root: '/ws',
      default: 'default',
      workspaces: [
        { name: 'default', default: true },
        { name: 'studio', default: false },
        { name: 'agent-made', default: false },
      ],
    }),
  )
  // the move drops that cached listing, so the sidebar reads the server's
  feed.move(workspace.current, 'workspaces')
  await waitFor(() => expect(screen.getByText('agent-made')).toBeTruthy())
})

it('work in the open workspace relists, so its last-used time stays true', async () => {
  render(Sidebar, { open: true })
  await waitFor(() => expect(screen.getByText('default')).toBeTruthy())
  const calls = api.listWorkspaces.mock.calls.length
  feed.move(workspace.current, 'gallery')
  await quiet()
  expect(api.listWorkspaces.mock.calls.length).toBe(calls + 1)
})

it('one feed poll that moves the workspaces and a content kind lists them once', async () => {
  render(Sidebar, { open: true })
  await waitFor(() => expect(screen.getByText('default')).toBeTruthy())
  // a feed calls a watcher once a poll however many of its kinds moved
  // (changes.svelte.ts), so one watcher for all of them is one listing
  const watching = feed
    .watched(workspace.current)
    .filter((kind) => kind === 'workspaces')
  expect(watching).toHaveLength(1)
})

it("a shut workspace's link follows a filter typed after it was drawn", async () => {
  render(Sidebar, { open: true })
  const shut = await screen.findByRole('link', { name: /default/ })
  setHashQuery({ q: 'cat', open: 'a.png' })
  await waitFor(() =>
    expect(shut.getAttribute('href')).toBe('#/ws/default/gallery?q=cat'),
  )
})
