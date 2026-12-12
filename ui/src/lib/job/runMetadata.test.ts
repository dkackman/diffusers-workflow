import { beforeEach, expect, it, vi } from 'vitest'
import { runMetadataReader } from './runMetadata'
import { api, resetApi } from '../test/apiMock'

// The job page reads each output's embedded record for its seed line: the
// lean read, which decodes no soundtrack and carries no workflow (#1899)

vi.mock('../api', async () => (await import('../test/apiMock')).apiModule())

const kinds: Record<string, string> = {
  'run/a.mp4': 'video',
  'run/b.png': 'image',
  'run/c.wav': 'audio',
}
const kindOf = (file: string) => kinds[file] ?? null

beforeEach(() => {
  resetApi()
  api.galleryMetadata.mockImplementation((name: string) =>
    Promise.resolve({
      name,
      metadata: { arguments: { seed: 7 }, workflow_omitted: true },
      media: name.endsWith('.otioz') ? { tracks: [] } : null,
      inputs: [],
    }),
  )
})

it('every output is asked for the lean read, in its own workspace', async () => {
  const read = runMetadataReader()
  const found = await read(
    ['run/a.mp4', 'run/b.png', 'run/cut.otioz'],
    kindOf,
    'w',
  )
  expect(api.galleryMetadata.mock.calls).toEqual([
    ['run/a.mp4', 'w', true],
    ['run/b.png', 'w', true],
    ['run/cut.otioz', 'w', true],
  ])
  // what the seed line reads is still there, and a timeline's summary
  expect(found.meta['run/a.mp4']).toEqual({
    arguments: { seed: 7 },
    workflow_omitted: true,
  })
  expect(found.media['run/cut.otioz']).toEqual({ tracks: [] })
})

it('an audio-only run asks its first output, lean, for the inputs alone', async () => {
  const read = runMetadataReader()
  await read(['run/c.wav'], kindOf, 'w')
  expect(api.galleryMetadata.mock.calls).toEqual([['run/c.wav', 'w', true]])
})
