/** Filing workspaces in the sidebar's folders. Every change - a drop, a menu
 * choice, a rename, an ungroup - is one placement written to the server, so
 * every browser shows it, and one undo that puts the old placement back. */
import { api } from './api'
import { action } from './action.svelte'
import { relistWorkspaces, workspace } from './workspace.svelte'
import type { Placing } from './wsGroups'

export const filing = action(
  async (place: Placing, message: string) => {
    const before = Object.fromEntries(
      Object.keys(place).map((name) => [name, workspace.placed[name] ?? null]),
    )
    await api.placeWorkspaces(place)
    await relistWorkspaces()
    return { message, before }
  },
  {
    doing: 'change the folder',
    undo: ({ message, before }) => ({
      message,
      revert: async () => {
        await api.placeWorkspaces(before)
        await relistWorkspaces()
      },
    }),
  },
)
