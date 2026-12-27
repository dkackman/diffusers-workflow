import { cleanup, render, screen } from '@testing-library/svelte'
import { afterEach, expect, it, vi } from 'vitest'
import LazyPage from './LazyPage.svelte'
import ErrorLine from './ErrorLine.svelte'

const page = { default: ErrorLine }
const props = { error: new Error('x'), doing: 'read it' }

afterEach(cleanup)

it('says the page is loading, then shows it with its props', async () => {
  const load = vi.fn(async () => page)
  render(LazyPage, { props: { load, props } } as never)
  expect(screen.getByRole('status').getAttribute('aria-label')).toBe(
    'loading the page',
  )
  expect(await screen.findByText(/Couldn't read it/)).toBeTruthy()
  expect(screen.queryByLabelText('loading the page')).toBeNull()
})

it('draws a page already read at once, without fetching it again', async () => {
  const load = vi.fn(async () => page)
  const first = render(LazyPage, { props: { load, props } } as never)
  await screen.findByText(/Couldn't read it/)
  first.unmount()
  render(LazyPage, { props: { load, props } } as never)
  expect(screen.getByText(/Couldn't read it/)).toBeTruthy()
  expect(load).toHaveBeenCalledTimes(1)
})

it('says so when the page cannot be fetched, with a Retry', async () => {
  const load = async () => {
    throw new TypeError('Failed to fetch dynamically imported module')
  }
  render(LazyPage, { props: { load, props } } as never)
  expect(await screen.findByText(/Couldn't load this page/)).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Retry' })).toBeTruthy()
})
