import { afterEach, expect, it, vi } from 'vitest'
import { rowClick } from './rowClick'

afterEach(() => document.body.replaceChildren())

function row() {
  document.body.innerHTML =
    '<table><tbody><tr><td><a href="#/there">job</a></td><td><span>1m</span><button>up</button></td></tr></tbody></table>'
  document.querySelector('tbody')!.addEventListener('click', rowClick)
  const opened = vi.fn((e: Event) => e.preventDefault())
  document.querySelector('a')!.addEventListener('click', opened)
  return opened
}
const click = (on: string, init: MouseEventInit = {}) =>
  document
    .querySelector(on)!
    .dispatchEvent(
      new MouseEvent('click', { bubbles: true, cancelable: true, ...init }),
    )

it('a click anywhere on the row opens its link, with the keys held', () => {
  const opened = row()
  click('span', { metaKey: true })
  expect(opened).toHaveBeenCalledTimes(1)
  expect((opened.mock.calls[0][0] as MouseEvent).metaKey).toBe(true)
})

it('the link itself opens once, and a button in the row keeps its click', () => {
  const opened = row()
  click('a')
  expect(opened).toHaveBeenCalledTimes(1)
  click('button')
  expect(opened).toHaveBeenCalledTimes(1)
})
