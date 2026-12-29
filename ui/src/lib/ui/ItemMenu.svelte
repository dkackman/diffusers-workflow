<script lang="ts" generics="Id extends string">
  import Ellipsis from '@lucide/svelte/icons/ellipsis'
  import { buttonVariants } from '../kit/button'
  import * as DropdownMenu from '../kit/dropdown-menu'
  import { holdLayer, portalTarget } from './layers.svelte'
  import type { MenuEntry } from './itemMenu'

  // The "more actions" button of a row, or of the request's header, and
  // the list it opens. What the list holds is the caller's (request/menuEntries.ts, WorkspaceTree)
  let {
    label,
    entries,
    onselect,
    size = 'sm',
  }: {
    /** Names the button and the list: "More actions for {title}" */
    label: string
    entries: MenuEntry<Id>[]
    /** An action entry was chosen, by its id */
    onselect: (id: Id) => void
    size?: 'xs' | 'sm' | 'md'
  } = $props()

  let open = $state(false)
  $effect(() => {
    if (open) return holdLayer()
  })
  const portal = portalTarget(() => open)
</script>

<DropdownMenu.Root bind:open>
  <DropdownMenu.Trigger
    class="text-muted-foreground {buttonVariants({
      variant: 'ghost',
      size: size === 'xs' ? 'icon-xs' : size === 'md' ? 'icon' : 'icon-sm',
    })}"
    aria-label={label}
    title={label}
  >
    <Ellipsis />
  </DropdownMenu.Trigger>
  <DropdownMenu.Content
    align="end"
    class="w-auto max-w-[90vw]"
    aria-label={label}
    portalProps={{ to: portal.to }}
  >
    {#each entries as entry, i (i)}
      {#if entry.kind === 'rule'}
        <DropdownMenu.Separator />
      {:else if entry.kind === 'link'}
        <DropdownMenu.Item>
          {#snippet child({ props })}
            <a {...props} href={entry.href}>{entry.label}</a>
          {/snippet}
        </DropdownMenu.Item>
      {:else}
        <DropdownMenu.Item
          disabled={entry.disabled}
          variant={entry.danger ? 'destructive' : 'default'}
          onSelect={() => onselect(entry.id)}
        >
          {entry.label}
        </DropdownMenu.Item>
      {/if}
    {/each}
  </DropdownMenu.Content>
</DropdownMenu.Root>
