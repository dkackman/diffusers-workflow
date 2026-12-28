// What a hub download fetches, as one label (#1781): a whole repo by its id,
// a subset of it as `repo (components: a, b)`, one file as `repo/filename`.
// The fields are the server's (dw/hub_downloads.py's download entry); an entry
// with no `kind` is a whole repo, as every one was before the prefetch.
import type { ModelDownload } from './types'

type Fetched = Pick<
  ModelDownload,
  'repo_id' | 'kind' | 'components' | 'filename'
>

export function downloadLabel(download: Fetched): string {
  if (download.kind === 'file' && download.filename)
    return `${download.repo_id}/${download.filename}`
  if (download.kind === 'components' && download.components?.length)
    return `${download.repo_id} (components: ${download.components.join(', ')})`
  return download.repo_id
}
