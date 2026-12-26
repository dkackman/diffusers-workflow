import { describe, expect, it } from 'vitest'
import {
  folderNameError,
  groupWorkspaces,
  membersOf,
  moveTo,
  moveToNew,
  newFolderName,
  splitName,
  type Placed,
  type WsFolder,
} from './wsGroups'

const none = { hidden: [], open: 'default' }
const list = (names: string[], placed: Placed = {}, opts = {}) =>
  groupWorkspaces(names, { ...none, placed, ...opts }).entries
/** The tree as text: `Films[a b]`, an automatic folder as `films*[...]` */
const drawn = (names: string[], placed?: Placed, opts?: object) =>
  list(names, placed, opts)
    .map((e) =>
      e.kind === 'ws'
        ? e.name
        : `${e.name}${e.auto ? '*' : ''}[${e.names.join(' ')}]`,
    )
    .join(' ')
const folder = (names: string[], placed?: Placed) =>
  list(names, placed).find((e) => e.kind === 'folder') as WsFolder

const RUN = ['reg-a', 'reg-b', 'reg-c']

describe('groupWorkspaces', () => {
  it('draws the default first, then folders by name, then the rest', () => {
    expect(
      drawn(['default', 'alaska', 'bench', 'zoo', ...RUN], {
        zoo: 'Films',
        bench: 'Films',
      }),
    ).toBe('default Films[bench zoo] reg*[reg-a reg-b reg-c] alaska')
  })

  it('does not group a pair by prefix', () => {
    expect(drawn(['reg-a', 'reg-b'])).toBe('reg-a reg-b')
  })

  it('never groups by prefix what a person took out of a folder', () => {
    expect(drawn(RUN, { 'reg-a': '', 'reg-b': '', 'reg-c': '' })).toBe(
      'reg-a reg-b reg-c',
    )
  })

  it('never files the default workspace', () => {
    expect(drawn(['default', 'a'], { default: 'Films', a: 'Films' })).toBe(
      'default Films[a]',
    )
  })

  it('leaves hidden names out, except the open one', () => {
    const hidden = ['alaska', 'bench']
    const got = groupWorkspaces(['default', 'alaska', 'bench'], {
      hidden,
      open: 'bench',
    })
    expect(got.entries.map((e) => e.name)).toEqual(['default', 'bench'])
    expect(got.hidden).toEqual(['alaska'])
  })

  it('hiding names can dissolve an automatic folder', () => {
    expect(drawn(RUN, {}, { hidden: ['reg-a'] })).toBe('reg-b reg-c')
  })
})

describe('moving', () => {
  const after = (names: string[], placed: Placed, change: object) =>
    drawn(names, { ...placed, ...change })

  it('one out of an automatic folder leaves the rest in a real one', () => {
    const change = moveTo(list(RUN), 'reg-b', '')
    expect(after(RUN, {}, change)).toBe('reg[reg-a reg-c] reg-b')
  })

  it('one into an automatic folder makes it real', () => {
    const names = ['alaska', ...RUN]
    const change = moveTo(list(names), 'alaska', folder(names))
    expect(after(names, {}, change)).toBe('reg[alaska reg-a reg-b reg-c]')
  })

  it('the last one out takes the folder with it', () => {
    const placed = { a: 'Films' }
    expect(after(['a'], placed, moveTo(list(['a'], placed), 'a', ''))).toBe('a')
  })

  it('two together make a folder, and only they move', () => {
    const change = moveToNew(list(['a', 'b', 'c']), ['a', 'b'], 'New folder')
    expect(change).toEqual({ a: 'New folder', b: 'New folder' })
  })

  it('a rename takes along the workspaces this browser hides', () => {
    const placed = { a: 'Films', b: 'Films', c: 'Other' }
    const shown = groupWorkspaces(['a', 'b', 'c'], {
      hidden: ['b'],
      open: 'c',
      placed,
    }).entries.find((e) => e.name === 'Films') as WsFolder
    expect(shown.names).toEqual(['a'])
    expect(membersOf(shown, placed)).toEqual(['a', 'b'])
  })
})

describe('folder names', () => {
  it('a new one is the prefix its workspaces share, else New folder', () => {
    expect(newFolderName(['reg-a', 'reg-b'], {})).toBe('reg')
    expect(newFolderName(['reg-a', 'alaska'], {})).toBe('New folder')
    expect(newFolderName(['reg-a'], {})).toBe('New folder')
  })

  it('is numbered past the ones there', () => {
    const placed = { a: 'New folder', b: 'new folder 2' }
    expect(newFolderName(['c'], placed)).toBe('New folder 3')
  })

  it('cannot be empty, too long or another folder’s, but can change case', () => {
    const placed = { a: 'Films', b: 'Tests' }
    expect(folderNameError('', 'Films', placed)).toBeTruthy()
    expect(folderNameError('x'.repeat(101), 'Films', placed)).toBeTruthy()
    expect(folderNameError('tests', 'Films', placed)).toMatch(/already/)
    expect(folderNameError('films', 'Films', placed)).toBeNull()
  })
})

describe('splitName', () => {
  it('sets the folder prefix apart from the rest of the name', () => {
    expect(splitName('regression-a', 'regression')).toEqual({
      said: 'regression-',
      own: 'a',
    })
  })
  it('keeps the whole name outside a folder or when nothing would be left', () => {
    expect(splitName('alaska')).toEqual({ said: '', own: 'alaska' })
    expect(splitName('regression-', 'regression').own).toBe('regression-')
    expect(splitName('alaska', 'Films').own).toBe('alaska')
  })
})
