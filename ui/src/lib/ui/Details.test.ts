import { cleanup, fireEvent, render, screen } from '@testing-library/svelte'
import { afterEach, expect, it, vi } from 'vitest'
import Details from './Details.svelte'

const writeText = vi.fn(() => Promise.resolve())
vi.stubGlobal('navigator', { clipboard: { writeText } })
vi.mock('../toast', () => ({ notify: { error: vi.fn(), success: vi.fn() } }))

afterEach(() => {
  cleanup()
  writeText.mockClear()
})

it('shows the summary, hides the detail until opened, copies it', async () => {
  const { container } = render(Details, {
    props: { summary: 'Engine detail', detail: 'Traceback line 1\nline 2' },
  })
  expect(screen.getByText('Engine detail')).toBeTruthy()
  const summary = screen.getByRole('button', { name: 'Engine detail' })
  expect(summary.getAttribute('aria-expanded')).toBe('false')
  await fireEvent.click(summary)
  expect(summary.getAttribute('aria-expanded')).toBe('true')
  expect(container.querySelector('pre')?.textContent).toBe(
    'Traceback line 1\nline 2',
  )
  await fireEvent.click(
    screen.getByRole('button', { name: 'copy engine detail' }),
  )
  expect(writeText).toHaveBeenCalledWith('Traceback line 1\nline 2')
})

it('renders nothing when there is no detail', () => {
  render(Details, { props: { summary: 'Engine detail', detail: '' } })
  expect(screen.queryByRole('button')).toBeNull()
})
