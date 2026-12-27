import Checkmark from 'carbon-icons-svelte/lib/Checkmark.svelte'
import { cleanup, fireEvent, render, screen } from '@testing-library/svelte'
import { afterEach, describe, expect, it, vi } from 'vitest'
import Segmented from './Segmented.svelte'

const options = [
  { value: 'compact', label: 'compact', title: 'one line per area' },
  { value: 'full', label: 'full' },
]

describe('Segmented', () => {
  afterEach(cleanup)

  it('marks the chosen option pressed and reports a pick', async () => {
    const onselect = vi.fn()
    render(Segmented, {
      props: { options, value: 'compact', onselect, label: 'detail' },
    })
    expect(
      screen
        .getByRole('button', { name: 'compact' })
        .getAttribute('aria-pressed'),
    ).toBe('true')
    const full = screen.getByRole('button', { name: 'full' })
    expect(full.getAttribute('aria-pressed')).toBe('false')
    await fireEvent.click(full)
    expect(onselect).toHaveBeenCalledWith('full')
  })

  it('an icon option', () => {
    render(Segmented, {
      props: {
        options: [{ value: 'grid', label: 'grid', icon: Checkmark }],
        value: 'grid',
        onselect: () => {},
        label: 'view',
      },
    })
    const button = screen.getByRole('button', { name: 'grid' })
    const icon = button.querySelector('svg')
    expect(icon?.getAttribute('width')).toBe('16')
    // the icon goes before the label
    expect(button.firstElementChild).toBe(icon)
  })

  it('a press on the chosen option keeps it chosen', async () => {
    const onselect = vi.fn()
    render(Segmented, {
      props: { options, value: 'full', onselect, label: 'd' },
    })
    const full = screen.getByRole('button', { name: 'full' })
    await fireEvent.click(full)
    expect(full.getAttribute('aria-pressed')).toBe('true')
    expect(onselect).not.toHaveBeenCalled()
  })

  it('is a named group', () => {
    render(Segmented, {
      props: { options, value: 'full', onselect: () => {}, label: 'detail' },
    })
    expect(screen.getByRole('toolbar', { name: 'detail' })).toBeTruthy()
  })
})
