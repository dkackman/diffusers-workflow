/** What a "more actions" menu (ItemMenu.svelte) can hold */
export type MenuEntry<Id extends string = string> =
  | {
      kind: 'action'
      id: Id
      label: string
      danger?: boolean
      disabled?: boolean
    }
  | { kind: 'link'; id: string; label: string; href: string }
  | { kind: 'rule' }
