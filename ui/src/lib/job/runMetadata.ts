// What the job page's Results panel reads about a run's outputs: the
// generation metadata embedded in each image and the summary of each .otioz
// timeline, keyed by file - per file rather than per step, since each image
// of a batch carries its own seed - and the run's inputs, which are the same
// whichever output asks. Images, videos and timelines: a video carries its
// recipe when it was saved with embed_metadata. Audio is untagged, so it is
// not asked. A run that wrote none of those (audio only) asks its first
// output once, for the inputs alone. Every read is the lean one: the route
// would otherwise decode and hash each soundtrack and send each file's whole
// workflow, and the panel shows neither (#1899) - an image's and a
// timeline's `media` come either way.
import { api } from '../api'
import type { GalleryInput, GalleryMetadata } from '../types'

type Fields = Record<string, unknown> | null

export interface RunMetadata {
  meta: Record<string, Fields>
  media: Record<string, Fields>
  inputs: GalleryInput[]
  /** Whether each file read is starred, as that read says: the route
   * names `starred` only when it is, so a read without it says no. Read
   * once, so it is the viewer's stand-in, never a tile's badge */
  starred: Record<string, boolean>
}

export const isBundle = (file: string) => file.toLowerCase().endsWith('.otioz')

/** The files of `files` the panel asks about, by what `kindOf` says each is */
function lookups(files: string[], kindOf: (file: string) => string | null) {
  const asked = files.filter(
    (file) =>
      kindOf(file) === 'image' || kindOf(file) === 'video' || isBundle(file),
  )
  return { asked, probe: asked.length ? [] : files.slice(0, 1) }
}

/** A reader for one job's outputs. A file is asked once: a read still in
 * flight or answered is reused by the next call, and only a failed one is
 * asked again - so a call for the run's files as they grow, or after the
 * gallery moved, asks only what is new or failed */
export function runMetadataReader() {
  // Not reactive: what has been asked is bookkeeping, never shown
  const asked = new Map<string, Promise<GalleryMetadata | null>>()
  const ask = (file: string, workspace: string) => {
    const held = asked.get(file)
    if (held) return held
    const reply = api.galleryMetadata(file, workspace, true).catch(() => {
      asked.delete(file)
      return null
    })
    asked.set(file, reply)
    return reply
  }
  return async function read(
    files: string[],
    kindOf: (file: string) => string | null,
    workspace: string,
  ): Promise<RunMetadata> {
    const { asked: wanted, probe } = lookups(files, kindOf)
    const replies = await Promise.all(
      [...wanted, ...probe].map((file) => ask(file, workspace)),
    )
    const found: RunMetadata = { meta: {}, media: {}, inputs: [], starred: {} }
    ;[...wanted, ...probe].forEach((file, i) => {
      if (replies[i]) found.starred[file] = replies[i]!.starred === true
    })
    wanted.forEach((file, i) => {
      found.meta[file] = (replies[i]?.metadata as Fields) ?? null
      if (isBundle(file))
        found.media[file] = (replies[i]?.media as Fields) ?? null
    })
    found.inputs = replies.find((r) => r?.inputs?.length)?.inputs ?? []
    return found
  }
}
