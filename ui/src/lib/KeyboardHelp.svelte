<script lang="ts">
  import {
    Button,
    DescriptionList,
    DescriptionListItem,
    Kbd,
  } from 'carbon-components-svelte'
  import Modal from './ui/Modal.svelte'

  let { open = $bindable(false) }: { open?: boolean } = $props()

  // Alternatives are separate shortcuts, as Carbon's Kbd writes one
  const KEYS: [string[], string][] = [
    [['Mod+S'], 'save (workflow & prompt editors)'],
    [['Mod+Enter'], 'validate & run (workflow editor)'],
    [['Escape'], 'close this help, the gallery drawer, and other panels'],
    [['ArrowLeft', 'ArrowRight'], 'previous / next file (gallery details)'],
    [
      ['Delete', 'Meta+Backspace'],
      'delete the open file and show the next (gallery details)',
    ],
    [['S'], 'star / unstar the open file (gallery details)'],
    [
      ['ArrowUp', 'ArrowDown'],
      "move the item one place (a request item's reorder handle)",
    ],
    [
      ['Home', 'End'],
      "move the item to the top / bottom of the plan (a request item's reorder handle)",
    ],
    [['/'], "search this page's list"],
    [['?'], 'show this help'],
  ]
</script>

<Modal bind:open label="Keyboard shortcuts" size="sm">
  <DescriptionList layout="horizontal">
    {#each KEYS as [shortcuts, does] (does)}
      <DescriptionListItem>
        <span slot="term">
          {#each shortcuts as shortcut, i (shortcut)}{#if i}&nbsp;/&nbsp;{/if}<Kbd
              {shortcut}
            />{/each}
        </span>
        {does}
      </DescriptionListItem>
    {/each}
  </DescriptionList>
  {#snippet footer()}
    <Button kind="secondary" onclick={() => (open = false)}>Close</Button>
  {/snippet}
</Modal>
