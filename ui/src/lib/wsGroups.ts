/** The sidebar's workspace tree, one level deep: the default workspace, then
 * the folders, then the workspaces outside every folder.
 *
 * A folder is one a person made (`placed`, kept on the server), or an
 * automatic one: names sharing a prefix (the part before the first '-') fold
 * together once there are `min` of them. A workspace a person has placed, in
 * a folder or outside every one (''), is never grouped automatically, and
 * changing an automatic folder makes it a real one (`frozen`), so the
 * sidebar never undoes what a person did. Names this browser hid are left
 * out, but never the open workspace: hiding the page you are on would
 * strand you. */
import { MAX_NAME_LENGTH, compareNames } from './names'
import { DEFAULT_WORKSPACE } from './workspaceState.svelte'

/** Folder by workspace: '' is outside every folder, absent is never placed */
export type Placed = Record<string, string>
/** What a move asks the server for: null forgets the placement */
export type Placing = Record<string, string | null>

export type WsFolder = {
  kind: 'folder'
  /** Unique in the tree, and what "open" is remembered by */
  key: string
  /** The folder's name, or the shared prefix of an automatic one */
  name: string
  auto: boolean
  names: string[]
}
export type WsEntry = { kind: 'ws'; name: string } | WsFolder

const prefixOf = (name: string) => {
  const at = name.indexOf('-')
  return at > 0 ? name.slice(0, at) : null
}

/** A name as a row in its folder shows it: the part the folder's name
 * already says, then the part that tells it apart. Outside a folder, or when
 * nothing would be left, the whole name is shown. */
export function splitName(
  name: string,
  prefix?: string,
): { said: string; own: string } {
  const said = prefix ? `${prefix}-` : ''
  return name.startsWith(said) && name.length > said.length
    ? { said, own: name.slice(said.length) }
    : { said: '', own: name }
}

export const folderKey = (name: string, auto = false) =>
  `${auto ? 'auto' : 'folder'}:${name}`

export function groupWorkspaces(
  names: readonly string[],
  {
    hidden,
    open,
    placed = {},
    min = 3,
  }: {
    hidden: readonly string[]
    open: string
    placed?: Placed
    min?: number
  },
): { entries: WsEntry[]; hidden: string[] } {
  const shown = names.filter((n) => n === open || !hidden.includes(n))
  const loose = (n: string) => n === DEFAULT_WORKSPACE || n in placed
  const counts = new Map<string, number>()
  for (const n of shown) {
    const p = loose(n) ? null : prefixOf(n)
    if (p) counts.set(p, (counts.get(p) ?? 0) + 1)
  }
  const folders = new Map<string, WsFolder>()
  const rest: WsEntry[] = []
  for (const n of shown) {
    const p = loose(n) ? null : prefixOf(n)
    const auto = !!p && (counts.get(p) ?? 0) >= min
    const name = n === DEFAULT_WORKSPACE ? '' : auto ? p : placed[n]
    if (!name) {
      rest.push({ kind: 'ws', name: n })
      continue
    }
    const key = folderKey(name, auto)
    const folder = folders.get(key)
    if (folder) folder.names.push(n)
    else folders.set(key, { kind: 'folder', key, name, auto, names: [n] })
  }
  const isDefault = (e: WsEntry) => e.name === DEFAULT_WORKSPACE
  return {
    entries: [
      ...rest.filter(isDefault),
      ...[...folders.values()].sort((a, b) => compareNames(a.name, b.name)),
      ...rest.filter((e) => !isDefault(e)),
    ],
    hidden: names.filter((n) => n !== open && hidden.includes(n)),
  }
}

export const folderOf = (
  entries: readonly WsEntry[],
  name: string,
): WsFolder | undefined =>
  entries.find((e) => e.kind === 'folder' && e.names.includes(name)) as
    WsFolder | undefined

/** An automatic folder's workspaces placed in it by name: what a change to
 * one writes first, so the rest of it stays put */
const frozen = (folder: WsFolder | undefined): Placing =>
  folder?.auto
    ? Object.fromEntries(folder.names.map((n) => [n, folder.name]))
    : {}

/** Every workspace in a folder, those this browser hides included */
export const membersOf = (folder: WsFolder, placed: Placed): string[] =>
  folder.auto
    ? folder.names
    : Object.keys(placed).filter((n) => placed[n] === folder.name)

/** `name` into the folder `to`, or out of its own ('') */
export function moveTo(
  entries: readonly WsEntry[],
  name: string,
  to: WsFolder | '',
): Placing {
  return {
    ...frozen(folderOf(entries, name)),
    ...(to ? frozen(to) : {}),
    [name]: to ? to.name : '',
  }
}

/** Workspaces into a folder of a new name */
export function moveToNew(
  entries: readonly WsEntry[],
  names: readonly string[],
  folder: string,
): Placing {
  return Object.assign(
    {},
    ...names.map((n) => frozen(folderOf(entries, n))),
    ...names.map((n) => ({ [n]: folder })),
  )
}

/** Every folder name the server holds, a folder of hidden ones included */
const taken = (placed: Placed, name: string) =>
  Object.values(placed).some((f) => f && compareNames(f, name) === 0)

/** What a new folder is called until it is renamed: the prefix its
 * workspaces share, else "New folder", numbered past the ones there */
export function newFolderName(
  names: readonly string[],
  placed: Placed,
): string {
  const [first, ...others] = names.map(prefixOf)
  const base =
    others.length && first && others.every((p) => p === first)
      ? first
      : 'New folder'
  let name = base
  for (let n = 2; taken(placed, name); n++) name = `${base} ${n}`
  return name
}

/** Why a folder cannot be renamed so, or null */
export function folderNameError(
  name: string,
  from: string,
  placed: Placed,
): string | null {
  if (!name) return 'A folder needs a name'
  if ([...name].length > MAX_NAME_LENGTH)
    return `Use at most ${MAX_NAME_LENGTH} characters`
  if (compareNames(name, from) !== 0 && taken(placed, name))
    return `There is already a folder named ${name}`
  return null
}

/** A folder's name as the tree draws it: an automatic one says it is a prefix */
export const shownName = (folder: WsFolder) =>
  folder.auto ? `${folder.name}-…` : folder.name

/** Where a workspace's menu can move it: out of its folder, into another,
 * or into a new one. An entry's id is the folder's key, `out` or `new` */
export function moveMenu(
  entries: readonly WsEntry[],
  name: string,
): { kind: 'action'; id: string; label: string }[] {
  const from = folderOf(entries, name)
  const entry = (id: string, label: string) =>
    ({ kind: 'action', id, label }) as const
  return [
    ...(from ? [entry('out', `Move out of ${shownName(from)}`)] : []),
    ...entries.flatMap((e) =>
      e.kind === 'folder' && e !== from
        ? [entry(e.key, `Move to ${shownName(e)}`)]
        : [],
    ),
    entry('new', 'Move to a new folder'),
  ]
}
