import { afterEach, expect, it, vi } from 'vitest'
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from '@testing-library/svelte'
import Suggest from './Suggest.svelte'

afterEach(() => cleanup())

const suggestions = ['FluxPipeline', 'ZImagePipeline']
// jsdom has no layout: the listbox stays visibility:hidden, so it and its
// options are found by role with `hidden: true`
const options = () =>
  screen
    .queryAllByRole('option', { hidden: true })
    .map((o) => o.textContent?.trim())

it('offers the suggestions that match what was typed', async () => {
  render(Suggest, { props: { id: 'cls', value: '', suggestions } })
  const input = screen.getByRole('combobox')
  await fireEvent.input(input, { target: { value: 'flux' } })
  await waitFor(() => expect(options()).toEqual(['FluxPipeline']))
})

it('matches every typed word, in any order, as the list pages do', async () => {
  render(Suggest, { props: { id: 'cls', value: '', suggestions } })
  const input = screen.getByRole('combobox')
  await fireEvent.input(input, { target: { value: 'pipeline  IMAGE' } })
  await waitFor(() => expect(options()).toEqual(['ZImagePipeline']))
})

it('takes a chosen suggestion as the value', async () => {
  const onchange = vi.fn()
  render(Suggest, { props: { id: 'cls', value: '', suggestions, onchange } })
  const input = screen.getByRole('combobox')
  await fireEvent.input(input, { target: { value: 'Flux' } })
  const option = await waitFor(() =>
    screen.getByRole('option', { name: 'FluxPipeline', hidden: true }),
  )
  await fireEvent.pointerUp(option)
  await fireEvent.click(option)
  await waitFor(() =>
    expect((input as HTMLInputElement).value).toBe('FluxPipeline'),
  )
  expect(onchange).toHaveBeenLastCalledWith('FluxPipeline')
})

it('keeps typed text no suggestion matches, and offers nothing', async () => {
  const onchange = vi.fn()
  render(Suggest, { props: { id: 'cls', value: '', suggestions, onchange } })
  const input = screen.getByRole('combobox') as HTMLInputElement
  await fireEvent.input(input, { target: { value: 'MyOwnPipeline' } })
  await fireEvent.change(input, { target: { value: 'MyOwnPipeline' } })
  expect(input.value).toBe('MyOwnPipeline')
  expect(options()).toEqual([])
  expect(onchange).toHaveBeenLastCalledWith('MyOwnPipeline')
})

it('with no suggestions is a plain input', async () => {
  render(Suggest, { props: { id: 'cls', value: 'x', suggestions: [] } })
  const input = screen.getByRole('combobox')
  await fireEvent.input(input, { target: { value: 'xy' } })
  expect(screen.queryByRole('listbox', { hidden: true })).toBeNull()
})

it('opens for text typed before its suggestions arrived', async () => {
  const view = render(Suggest, {
    props: { id: 'cls', value: '', suggestions: [] as string[] },
  })
  const input = screen.getByRole('combobox')
  // the keydown is what opens Bits' root, as typing in a browser does
  await fireEvent.keyDown(input, { key: 'F' })
  await fireEvent.input(input, { target: { value: 'Flux' } })
  await view.rerender({ suggestions, value: 'Flux' })
  await waitFor(() => expect(options()).toEqual(['FluxPipeline']))
  expect(input.getAttribute('aria-expanded')).toBe('true')
})

it('never draws a list that is shut', async () => {
  const view = render(Suggest, {
    props: { id: 'cls', value: '', suggestions: [] as string[] },
  })
  const input = screen.getByRole('combobox')
  await fireEvent.keyDown(input, { key: 'F' })
  await fireEvent.input(input, { target: { value: 'Flux' } })
  await fireEvent.blur(input)
  await view.rerender({ suggestions })
  await new Promise((r) => setTimeout(r, 50))
  expect(input.getAttribute('aria-expanded')).toBe('false')
  expect(screen.queryByRole('listbox', { hidden: true })).toBeNull()
})

it('keeps its id, so a label names it', () => {
  const { container } = render(Suggest, {
    props: { id: 'cls', value: 'FluxPipeline', suggestions },
  })
  const label = document.createElement('label')
  label.htmlFor = 'cls'
  label.textContent = 'pipeline'
  container.prepend(label)
  expect((screen.getByLabelText('pipeline') as HTMLInputElement).value).toBe(
    'FluxPipeline',
  )
})

it('keeps typed text that a suggestion contains when Enter is pressed', async () => {
  const onchange = vi.fn()
  render(Suggest, {
    props: { id: 'cls', value: '', suggestions: ['variable:prompt'], onchange },
  })
  const input = screen.getByRole('combobox') as HTMLInputElement
  await fireEvent.input(input, { target: { value: 'prompt' } })
  await fireEvent.keyDown(input, { key: 'Enter' })
  expect(input.value).toBe('prompt')
  expect(onchange).not.toHaveBeenCalledWith('variable:prompt')
})

it('keeps typed text on Ctrl+Enter (validate & run), even after arrowing', async () => {
  render(Suggest, {
    props: { id: 'cls', value: '', suggestions: ['variable:prompt'] },
  })
  const input = screen.getByRole('combobox') as HTMLInputElement
  await fireEvent.input(input, { target: { value: 'prompt' } })
  await fireEvent.keyDown(input, { key: 'ArrowDown' })
  await fireEvent.keyDown(input, { key: 'Enter', ctrlKey: true })
  expect(input.value).toBe('prompt')
})

it('takes the suggestion arrowed to on Enter', async () => {
  const onchange = vi.fn()
  render(Suggest, { props: { id: 'cls', value: '', suggestions, onchange } })
  const input = screen.getByRole('combobox') as HTMLInputElement
  await fireEvent.input(input, { target: { value: 'Pipeline' } })
  await fireEvent.keyDown(input, { key: 'ArrowDown' })
  await fireEvent.keyDown(input, { key: 'Enter' })
  await waitFor(() => expect(suggestions).toContain(input.value))
  expect(onchange).toHaveBeenLastCalledWith(input.value)
})

it('takes the same suggestion again after the text was edited', async () => {
  const onchange = vi.fn()
  render(Suggest, { props: { id: 'cls', value: '', suggestions, onchange } })
  const input = screen.getByRole('combobox') as HTMLInputElement
  const pick = async () => {
    const option = await waitFor(() =>
      screen.getByRole('option', { name: 'FluxPipeline', hidden: true }),
    )
    await fireEvent.pointerUp(option)
    await fireEvent.click(option)
  }
  await fireEvent.input(input, { target: { value: 'Flux' } })
  await pick()
  await waitFor(() => expect(input.value).toBe('FluxPipeline'))
  await fireEvent.input(input, { target: { value: 'Flu' } })
  await pick()
  await waitFor(() => expect(input.value).toBe('FluxPipeline'))
  expect(onchange).toHaveBeenCalledTimes(2)
})

it('shows rows from `complete` in place of its suggestions', async () => {
  const complete = (text: string) =>
    text.startsWith('asset:')
      ? [
          {
            value: 'asset:cast/priya.png',
            label: 'cast/priya.png',
            media: {
              name: 'cast/priya.png',
              kind: 'image' as const,
              url: '/inputs/cast/priya.png',
              label: 'priya.png',
              workspace: 'default',
              thumb: '/inputs/cast/priya.png',
            },
            detail: 'the lead',
            badge: 'shared',
          },
        ]
      : null
  const onchange = vi.fn()
  render(Suggest, {
    props: { id: 'v', value: '', suggestions, complete, onchange },
  })
  const input = screen.getByRole('combobox') as HTMLInputElement
  await fireEvent.input(input, { target: { value: 'asset:' } })
  const option = await waitFor(() =>
    screen.getByRole('option', { name: /cast\/priya\.png/, hidden: true }),
  )
  expect(option.textContent).toContain('the lead')
  expect(option.textContent).toContain('shared')
  expect(option.querySelector('img')?.getAttribute('src')).toBe(
    '/inputs/cast/priya.png',
  )
  await fireEvent.pointerUp(option)
  await fireEvent.click(option)
  await waitFor(() => expect(input.value).toBe('asset:cast/priya.png'))
  expect(onchange).toHaveBeenLastCalledWith('asset:cast/priya.png')

  // Where `complete` has nothing to say, the plain suggestions stand
  await fireEvent.input(input, { target: { value: 'flux' } })
  await waitFor(() => expect(options()).toEqual(['FluxPipeline']))
})

it('keeps editing after a continuing row, and lists what it starts', async () => {
  const complete = (text: string) =>
    text === ''
      ? [{ value: 'asset:', detail: 'a file', continues: true }]
      : text === 'asset:'
        ? [{ value: 'asset:iris.png' }]
        : null
  const onchange = vi.fn()
  const oninput = vi.fn()
  render(Suggest, {
    props: { id: 'v', value: '', complete, onchange, oninput },
  })
  const input = screen.getByRole('combobox') as HTMLInputElement
  await fireEvent.keyDown(input, { key: 'ArrowDown' })
  const prefix = await waitFor(() =>
    screen.getByRole('option', { name: /asset:/, hidden: true }),
  )
  await fireEvent.pointerUp(prefix)
  await fireEvent.click(prefix)
  await waitFor(() => expect(input.value).toBe('asset:'))
  // a draft, not a commit: the field is still being written
  expect(oninput).toHaveBeenLastCalledWith('asset:')
  expect(onchange).not.toHaveBeenCalled()
  await waitFor(() => expect(options()).toEqual(['asset:iris.png']))
})

it('opens on focus only when asked to', async () => {
  const complete = () => [{ value: 'scenic' }]
  render(Suggest, { props: { id: 'a', value: '', complete } })
  await fireEvent.focus(screen.getByRole('combobox'))
  expect(
    screen.queryByRole('listbox', { hidden: true })?.getAttribute('data-state'),
  ).not.toBe('open')
})

const mediaRow = (kind: 'image' | 'audio', thumb: string | null) => ({
  value: 'asset:x',
  media: {
    name: 'x',
    kind,
    url: '/inputs/x',
    label: 'x',
    workspace: 'default',
    thumb,
  },
})

async function rowFor(item: ReturnType<typeof mediaRow>) {
  render(Suggest, {
    props: { id: 'v', value: '', complete: () => [item] },
  })
  await fireEvent.input(screen.getByRole('combobox'), {
    target: { value: 'asset:' },
  })
  return waitFor(() => screen.getByRole('option', { hidden: true }))
}

it('a row with a picture draws it as a tile', async () => {
  const option = await rowFor(mediaRow('image', '/thumb/x.png'))
  const tile = option.querySelector('.filetile')!
  expect(tile.classList).toContain('tile-row')
  expect(tile.querySelector('img')?.getAttribute('src')).toBe('/thumb/x.png')
})

it('a row without one draws its glyph', async () => {
  const option = await rowFor(mediaRow('audio', null))
  expect(option.querySelector('img')).toBeNull()
  expect(option.querySelector('.tile-glyph')?.textContent?.trim()).toBe('♪')
})
