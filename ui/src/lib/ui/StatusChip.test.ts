import { cleanup, render, screen } from '@testing-library/svelte'
import { afterEach, expect, it } from 'vitest'
import StatusChip from './StatusChip.svelte'

afterEach(cleanup)

it('a cancelled job has one look everywhere, and not the idle one', () => {
  const look = (status: string) => {
    const { container, unmount } = render(StatusChip, { props: { status } })
    const tag = container.querySelector('[data-slot=status]')!
    expect(tag.textContent?.trim()).toBe(status)
    const { className } = tag
    unmount()
    return className
  }
  const looks = ['running', 'succeeded', 'failed', 'cancelled', 'queued'].map(
    look,
  )
  expect(new Set(looks).size).toBe(looks.length)
})

it('says its own word when given a label', () => {
  render(StatusChip, { props: { status: 'queued', label: 'waiting' } })
  expect(screen.getByText('waiting')).toBeTruthy()
  expect(screen.queryByText('queued')).toBeNull()
})
