import { beforeEach, expect, it } from 'vitest'
import {
  keepPrefetch,
  prefetchKey,
  recallPrefetch,
  resetPrefetchMemory,
} from './prefetchMemory'
import type { PrefetchResult } from '../types'

// What Download now started is kept per target, tier and arguments (#1899)

const answer = (id: string) =>
  ({ started: [{ id }], skipped: [] }) as unknown as PrefetchResult

beforeEach(() => {
  sessionStorage.clear()
  resetPrefetchMemory()
})

it('one target on two tiers, or with other arguments, is two entries', () => {
  const best = prefetchKey('models/flux-dev', 'best', { steps: 28 })
  keepPrefetch(best, answer('d1'))
  expect(recallPrefetch(best)).toEqual(answer('d1'))
  expect(
    recallPrefetch(prefetchKey('models/flux-dev', 'draft', { steps: 28 })),
  ).toBeNull()
  expect(
    recallPrefetch(prefetchKey('models/flux-dev', 'best', { steps: 8 })),
  ).toBeNull()
  expect(recallPrefetch(prefetchKey('models/flux-dev', 'best'))).toBeNull()
})

it('the order the arguments are written in does not matter, at any depth', () => {
  const a = prefetchKey('m', 'best', {
    b: 1,
    a: { y: [1, { q: 1, p: 2 }], x: 2 },
  })
  const b = prefetchKey('m', 'best', {
    a: { x: 2, y: [1, { p: 2, q: 1 }] },
    b: 1,
  })
  expect(a).toBe(b)
  // a list's order is its meaning
  expect(prefetchKey('m', 'best', { a: [1, 2] })).not.toBe(
    prefetchKey('m', 'best', { a: [2, 1] }),
  )
})

it('no arguments and empty arguments are one entry', () => {
  expect(prefetchKey('m', 'best')).toBe(prefetchKey('m', 'best', {}))
})

it('the same object comes back on every call, and a reload keeps the answer', () => {
  const key = prefetchKey('m', 'best')
  keepPrefetch(key, answer('d1'))
  expect(recallPrefetch(key)).toBe(recallPrefetch(key))
  resetPrefetchMemory()
  expect(recallPrefetch(key)).toEqual(answer('d1'))
  keepPrefetch(key, null)
  resetPrefetchMemory()
  expect(recallPrefetch(key)).toBeNull()
})

it('entries stored under a bare target name are ignored, and dropped at the next write', () => {
  sessionStorage.setItem(
    'dw.prefetch',
    JSON.stringify({
      'models/flux-dev': answer('old'),
      '[not json': answer('x'),
    }),
  )
  const key = prefetchKey('models/flux-dev', 'best')
  expect(recallPrefetch(key)).toBeNull()
  keepPrefetch(key, answer('d1'))
  expect(
    Object.keys(JSON.parse(sessionStorage.getItem('dw.prefetch')!)),
  ).toEqual([key])
})

it('storage that is not an object of answers is a forgotten one', () => {
  sessionStorage.setItem('dw.prefetch', '{broken')
  expect(recallPrefetch(prefetchKey('m', 'best'))).toBeNull()
  resetPrefetchMemory()
  sessionStorage.setItem('dw.prefetch', '[1, 2]')
  expect(recallPrefetch(prefetchKey('m', 'best'))).toBeNull()
})
