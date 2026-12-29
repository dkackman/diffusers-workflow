<script lang="ts">
  import { Button } from './kit/button'
  import { Kbd, KbdGroup } from './kit/kbd'
  import Modal from './ui/Modal.svelte'

  let { open = $bindable(false) }: { open?: boolean } = $props()

  // Alternatives are separate shortcuts, each a chord of keys joined by +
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

  const apple = /Mac|iP(hone|ad|od)/.test(navigator.platform)
  const NAMES: Record<string, string> = {
    Mod: apple ? '⌘' : 'Ctrl',
    Meta: '⌘',
    Enter: '↵',
    Escape: 'Esc',
    ArrowLeft: '←',
    ArrowRight: '→',
    ArrowUp: '↑',
    ArrowDown: '↓',
    Backspace: '⌫',
  }
</script>

<Modal bind:open label="Keyboard shortcuts" size="sm">
  <dl class="divide-y">
    {#each KEYS as [shortcuts, does] (does)}
      <div class="flex items-center justify-between gap-6 py-2">
        <dt>{does}</dt>
        <dd class="flex shrink-0 items-center gap-1.5">
          {#each shortcuts as shortcut, i (shortcut)}
            {#if i}<span class="muted text-xs">or</span>{/if}
            <KbdGroup>
              {#each shortcut.split('+') as key (key)}
                <Kbd>{NAMES[key] ?? key}</Kbd>
              {/each}
            </KbdGroup>
          {/each}
        </dd>
      </div>
    {/each}
  </dl>
  {#snippet footer()}
    <Button variant="secondary" onclick={() => (open = false)}>Close</Button>
  {/snippet}
</Modal>
