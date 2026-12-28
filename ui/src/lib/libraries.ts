import type { AssetLibrary, LibraryRoot } from './types'

/** The directory a save lands in: the search path's writable workspace
 * root. Every library listing carries the path as `libraries`, in order;
 * there is no separate "writable dir" field. Empty when the library has no
 * such root (a workspace with no assets, say). It is a directory on the
 * server: what a run's base_dir needs, never text for a page - a page names
 * the folder (`workflows/`, or ASSET_FOLDERS). */
export function writableRoot(libraries: LibraryRoot[] | undefined): string {
  return (
    libraries?.find((l) => l.writable && l.origin === 'workspace')?.root ?? ''
  )
}

/** Where each asset library's files are, relative to the server's workspace.
 * The examples come from outside it, so they have no such place */
export const ASSET_FOLDERS: Record<AssetLibrary['origin'], string> = {
  workspace: 'assets/',
  common: 'common/assets/',
  examples: '',
}
