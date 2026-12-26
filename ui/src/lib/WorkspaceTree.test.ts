import {
  cleanup,
  createEvent,
  fireEvent,
  render,
  screen,
  waitFor,
} from '@testing-library/svelte'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import Sidebar from './Sidebar.svelte'
import { workspace } from './workspace.svelte'
import { api } from './test/apiMock'
import type { Placed } from './wsGroups'

vi.mock('./api', async () => (await import('./test/apiMock')).apiModule())
vi.mock('./changes.svelte', async () => ({
  changes: (await import('./test/feedMock')).feed.changes,
}))
const undo = vi.hoisted(() => vi.fn())
vi.mock('./toast', () => ({
  notify: { error: vi.fn(), success: vi.fn(), failure: vi.fn(), undo },
}))

// The server's file: what a placement writes, the next listing answers
let placed: Placed = {}
const NAMES = [
  'default',
  'alaska',
  'bench',
  'droplets',
  'reg-a',
  'reg-b',
  'reg-c',
]
api.listWorkspaces.mockImplementation(() =>
  Promise.resolve({
    workspace_root: '/ws',
    default: 'default',
    workspaces: NAMES.map((name) => ({
      name,
      default: name === 'default',
      ...(name in placed ? { folder: placed[name] } : {}),
    })),
  }),
)
api.placeWorkspaces.mockImplementation(
  (place: Record<string, string | null>) => {
    placed = Object.fromEntries(
      Object.entries({ ...placed, ...place }).filter(([, to]) => to !== null),
    ) as Placed
    return Promise.resolve({ placed })
  },
)

beforeEach(() => {
  localStorage.clear()
  placed = {}
  undo.mockClear()
  api.placeWorkspaces.mockClear()
  workspace.placed = {}
  location.hash = '#/ws/default/overview'
  window.dispatchEvent(new HashChangeEvent('hashchange'))
})
afterEach(cleanup)

async function sidebar() {
  render(Sidebar, { collapsed: false, onToggle: () => {} })
  await waitFor(() => expect(screen.getByTitle('alaska')).toBeTruthy())
}
const row = (name: string) => screen.getByTitle(name)
const folder = (name: RegExp) => screen.getByRole('button', { name })

async function drag(from: Element) {
  const event = createEvent.dragStart(from)
  Object.defineProperty(event, 'dataTransfer', {
    value: { types: ['text/uri-list'], setData: vi.fn() },
  })
  await fireEvent(from, event)
  // the drag is taken up once its start has been handled
  await new Promise((done) => setTimeout(done))
}
/** Whether a drop on `to` is taken: a refused one leaves dragover alone */
const accepts = async (to: Element) => !(await fireEvent.dragOver(to))

it('dropping one workspace on another makes a folder, ready to be named', async () => {
  await sidebar()
  await drag(row('alaska'))
  expect(await accepts(row('bench'))).toBe(true)
  await fireEvent.drop(row('bench'))
  const field = (await screen.findByLabelText(
    'folder name',
  )) as HTMLInputElement
  expect(placed).toEqual({ alaska: 'New folder', bench: 'New folder' })
  expect(document.activeElement).toBe(field)
  await fireEvent.input(field, { target: { value: 'Short films' } })
  await fireEvent.keyDown(field, { key: 'Enter' })
  await waitFor(() =>
    expect(placed).toEqual({ alaska: 'Short films', bench: 'Short films' }),
  )
  // still open under its new name
  await waitFor(() =>
    expect(folder(/^Short films/).getAttribute('aria-expanded')).toBe('true'),
  )
})

it('a drop on a folder files it there, and out of it again below the list', async () => {
  placed = { bench: 'Films' }
  await sidebar()
  await drag(row('alaska'))
  await fireEvent.drop(folder(/^Films/))
  await waitFor(() => expect(placed.alaska).toBe('Films'))
  await waitFor(() => expect(row('alaska').closest('.kids')).toBeTruthy())
  await drag(row('alaska'))
  await fireEvent.drop(screen.getByText('Move out of Films'))
  await waitFor(() => expect(placed).toEqual({ alaska: '', bench: 'Films' }))
})

it('the default workspace is neither dragged nor dropped on', async () => {
  await sidebar()
  await drag(row('default'))
  expect(await accepts(row('alaska'))).toBe(false)
  await drag(row('alaska'))
  expect(await accepts(row('default'))).toBe(false)
  expect(screen.queryByRole('button', { name: 'Move default' })).toBeNull()
  expect(api.placeWorkspaces).not.toHaveBeenCalled()
})

it('a drop where it already is does nothing', async () => {
  placed = { alaska: 'Films', bench: 'Films' }
  await sidebar().catch(() => {})
  await fireEvent.click(await screen.findByRole('button', { name: /^Films/ }))
  await drag(row('alaska'))
  expect(await accepts(row('alaska'))).toBe(false)
  expect(await accepts(row('bench'))).toBe(false)
})

it('undo puts back a workspace that was never placed as never placed', async () => {
  await sidebar()
  await drag(row('alaska'))
  await fireEvent.drop(folder(/^reg/))
  await waitFor(() => expect(undo).toHaveBeenCalled())
  expect(placed).toEqual({
    alaska: 'reg',
    'reg-a': 'reg',
    'reg-b': 'reg',
    'reg-c': 'reg',
  })
  undo.mock.lastCall![1]()
  await waitFor(() => expect(placed).toEqual({}))
})

it('the menu files, names and ungroups without a drag', async () => {
  await sidebar()
  await fireEvent.click(screen.getByRole('button', { name: 'Move alaska' }))
  await fireEvent.click(await screen.findByText('Move to a new folder'))
  const field = await screen.findByLabelText('folder name')
  await fireEvent.keyDown(field, { key: 'Escape' })
  expect(placed).toEqual({ alaska: 'New folder' })
  await fireEvent.click(
    await screen.findByRole('button', {
      name: 'Folder actions for New folder',
    }),
  )
  await fireEvent.click(await screen.findByText('Ungroup'))
  await waitFor(() => expect(placed).toEqual({ alaska: '' }))
})

it('a name another folder has is refused, and the field stays', async () => {
  placed = { alaska: 'Films', bench: 'Tests' }
  render(Sidebar, { collapsed: false, onToggle: () => {} })
  const films = await screen.findByRole('button', { name: /^Films/ })
  await fireEvent.keyDown(films, { key: 'F2' })
  const field = await screen.findByLabelText('folder name')
  await fireEvent.input(field, { target: { value: 'tests' } })
  await fireEvent.keyDown(field, { key: 'Enter' })
  expect(await screen.findByRole('alert')).toBeTruthy()
  expect(api.placeWorkspaces).not.toHaveBeenCalled()
})

it('the arrows walk the tree: into a folder, back to it, and shut', async () => {
  placed = { alaska: 'Films' }
  render(Sidebar, { collapsed: false, onToggle: () => {} })
  const films = await screen.findByRole('button', { name: /^Films/ })
  films.focus()
  const press = (key: string) =>
    fireEvent.keyDown(document.activeElement!, { key })
  await press('ArrowRight')
  expect(films.getAttribute('aria-expanded')).toBe('true')
  await press('ArrowRight')
  expect(document.activeElement).toBe(row('alaska'))
  await press('ArrowLeft')
  expect(document.activeElement).toBe(films)
  await press('ArrowLeft')
  expect(films.getAttribute('aria-expanded')).toBe('false')
})

it('a folder opens for the workspace in it, and can still be shut', async () => {
  placed = { alaska: 'Films' }
  location.hash = '#/ws/alaska/gallery'
  window.dispatchEvent(new HashChangeEvent('hashchange'))
  render(Sidebar, { collapsed: false, onToggle: () => {} })
  const films = await screen.findByRole('button', { name: /^Films/ })
  await waitFor(() => expect(films.getAttribute('aria-expanded')).toBe('true'))
  await fireEvent.click(films)
  expect(films.getAttribute('aria-expanded')).toBe('false')
  expect(films.classList).toContain('holds')
})

it("the open workspace's pages fold away and come back", async () => {
  await sidebar()
  const fold = screen.getByRole('button', { name: 'default pages' })
  await fireEvent.click(fold)
  expect(fold.getAttribute('aria-expanded')).toBe('false')
  await fireEvent.click(fold)
  expect(screen.getByRole('link', { name: 'Gallery' })).toBeTruthy()
})

it('taking one out of an open automatic folder leaves it open', async () => {
  await sidebar()
  await fireEvent.click(folder(/^reg/))
  await drag(row('reg-b'))
  await fireEvent.drop(screen.getByText('Move out of reg-…'))
  await waitFor(() =>
    expect(placed).toEqual({ 'reg-a': 'reg', 'reg-b': '', 'reg-c': 'reg' }),
  )
  await waitFor(() => expect(folder(/^reg/).textContent).not.toContain('…'))
  expect(folder(/^reg/).getAttribute('aria-expanded')).toBe('true')
})
