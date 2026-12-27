<script lang="ts">
  import Book from '@lucide/svelte/icons/book'
  import Braces from '@lucide/svelte/icons/braces'
  import CircleHelp from '@lucide/svelte/icons/circle-help'
  import Keyboard from '@lucide/svelte/icons/keyboard'
  import ListTree from '@lucide/svelte/icons/list-tree'
  import { buttonVariants } from './kit/button'
  import * as DropdownMenu from './kit/dropdown-menu'

  // Where to read more: the shortcuts, the docs, the schema and the API
  let {
    open = $bindable(false),
    onshortcuts,
  }: { open?: boolean; onshortcuts: () => void } = $props()

  const LINKS = [
    {
      icon: Book,
      href: 'https://github.com/dkackman/diffusers-workflow#documentation',
      label: 'Documentation on GitHub',
      away: true,
    },
    { icon: ListTree, href: '#/server/schema', label: 'Workflow schema' },
    {
      icon: Braces,
      href: '/docs',
      label: 'API reference (OpenAPI)',
      away: true,
    },
  ]
</script>

<DropdownMenu.Root bind:open>
  <DropdownMenu.Trigger
    class={buttonVariants({ variant: 'ghost', size: 'icon-sm' })}
    aria-label="Help"
    title="Help"
  >
    <CircleHelp />
  </DropdownMenu.Trigger>
  <DropdownMenu.Content align="end" class="w-60">
    <DropdownMenu.Item onSelect={onshortcuts}>
      <Keyboard /> Keyboard shortcuts
    </DropdownMenu.Item>
    {#each LINKS as { icon: Icon, href, label, away } (href)}
      <DropdownMenu.Item>
        {#snippet child({ props })}
          <a
            {...props}
            {href}
            target={away ? '_blank' : undefined}
            rel={away ? 'noopener' : undefined}
          >
            <Icon />
            {label}
          </a>
        {/snippet}
      </DropdownMenu.Item>
    {/each}
  </DropdownMenu.Content>
</DropdownMenu.Root>
