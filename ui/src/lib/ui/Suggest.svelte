<script lang="ts">
  import { Combobox } from 'bits-ui'
  import { portalTarget } from './layers.svelte'
  import OutputTile from './OutputTile.svelte'
  import type { SuggestItem } from './suggest'
  import { matchWords } from '../matchWords'

  let {
    value = $bindable(''),
    suggestions = [],
    complete = undefined,
    openOnFocus = false,
    onchange = undefined,
    oninput = undefined,
    ...rest
  }: {
    value?: string
    suggestions?: readonly string[]
    /** Rows for what has been typed so far, in place of `suggestions` -
     * or null to fall back on them. How a field offers a library once a
     * reference prefix starts it, searched and shown with thumbnails */
    complete?: (text: string) => SuggestItem[] | null
    /** Show the list as soon as the field is focused, for a field that
     * exists to search (the stored-prompt picker); others wait for typing,
     * so tabbing through a form never pops a list over each field */
    openOnFocus?: boolean
    /** The committed value: a chosen suggestion, or typed text on change */
    onchange?: (value: string) => void
    /** Each keystroke's text, for a caller that drafts as it goes */
    oninput?: (value: string) => void
  } & Omit<
    Combobox.InputProps,
    'value' | 'defaultValue' | 'onchange' | 'oninput'
  > = $props()

  // A long class list is offered a page at a time; typing narrows it
  const MAX_SHOWN = 50

  // The completion's rows first, then the plain suggestions that match and
  // that it did not already offer
  function matching(text: string): SuggestItem[] {
    const completed = complete?.(text) ?? []
    const offered = new Set(completed.map((item) => item.value))
    const plain = suggestions
      .filter((s) => !offered.has(s) && matchWords(text, s))
      .map((value) => ({ value }))
    return [...completed, ...plain].slice(0, MAX_SHOWN)
  }

  let open = $state(false)
  const portal = portalTarget(() => open)
  const shown = $derived(matching(value ?? ''))
  // Bits is a select: it keeps the row it last took, so taking that row
  // again would deselect it, and it takes its highlighted row on Enter.
  // Here a suggestion is an offer - each pick is fresh, and Enter takes a
  // row only when the user arrowed to it; otherwise the typed text stands
  let picked = $state('')
  let navigated = false
  // Typed text whose rows had not arrived yet - a library or class list
  // still loading as it was typed. When they land, the list opens for it
  // rather than waiting for the next keystroke
  let awaiting = $state(false)
  $effect(() => {
    if (awaiting && shown.length) {
      open = true
      awaiting = false
    }
  })
</script>

<!-- Free text with suggestions, as a <datalist> offered: what is typed is
     the value, and a suggestion is an offer that replaces it when chosen.
     Nothing matching, nothing shown. -->
<Combobox.Root
  type="single"
  bind:open
  bind:value={picked}
  inputValue={value ?? ''}
  onValueChange={(chosen) => {
    if (!chosen) return
    // Read before the value changes, which recomputes the rows
    const continues = shown.find((item) => item.value === chosen)?.continues
    picked = ''
    value = chosen
    if (continues) {
      // A prefix: still typing, so a draft rather than a commit, and the
      // list reopens on what that prefix offers once Bits has closed it
      oninput?.(chosen)
      navigated = false
      setTimeout(() => {
        if (shown.length) open = true
        else awaiting = true
      })
      return
    }
    onchange?.(chosen)
  }}
>
  <Combobox.Input
    {...rest}
    autocomplete="off"
    oninput={(e) => {
      value = e.currentTarget.value
      navigated = false
      oninput?.(value)
      open = matching(value).length > 0
      awaiting = !open && (!suggestions.length || !!complete?.(value))
    }}
    onblur={() => (awaiting = false)}
    onfocus={() => {
      if (openOnFocus && shown.length) open = true
    }}
    onkeydown={(e) => {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        navigated = true
        // An empty field lists what it can start - the reference prefixes -
        // when asked, rather than on focus
        if (!open && shown.length) open = true
      } else if (e.key === 'Escape') {
        awaiting = false
      } else if (e.key === 'Enter' && (!navigated || e.ctrlKey || e.metaKey)) {
        awaiting = false
        // Prevented here, Bits' own Enter handling is skipped; Ctrl/Cmd+Enter
        // (validate & run) still reaches the page, with the typed text
        e.preventDefault()
        open = false
        onchange?.(e.currentTarget.value)
      }
    }}
    onchange={(e) => onchange?.(e.currentTarget.value)}
  />
  <!-- Only while open: Bits still counts the content as present after an
       open that had no rows, and a shut list mounted into it is drawn but
       never positioned, off the top of the window -->
  {#if open && shown.length}
    <Combobox.Portal to={portal.to}>
      <Combobox.Content class="ui-suggest panel">
        {#each shown as item (item.value)}
          <Combobox.Item
            value={item.value}
            label={item.value}
            class={item.media || item.detail ? 'rich' : ''}
          >
            {#if item.media}
              <OutputTile file={item.media} size="row" caption="none" alt="" />
            {/if}
            <span class="text">
              <span class="name">{item.label ?? item.value}</span>
              {#if item.detail}<span class="detail">{item.detail}</span>{/if}
            </span>
            {#if item.badge}<span class="badge">{item.badge}</span>{/if}
          </Combobox.Item>
        {/each}
      </Combobox.Content>
    </Combobox.Portal>
  {/if}
</Combobox.Root>

<style>
  /* The list is portalled to the body, outside this component's scope, so
     its rules are global - kept here beside the markup they style */
  :global(.ui-suggest) {
    position: relative;
    z-index: var(--layer-popover);
    /* as wide as the field it suggests for, which Bits exposes */
    width: var(--bits-combobox-anchor-width);
    min-width: 12rem;
    max-height: min(320px, 50vh);
    overflow-y: auto;
    padding: var(--space-1) 0;
    font-family: var(--font-mono);
    font-size: 0.8rem;
  }
  :global(.ui-suggest [data-combobox-item]) {
    /* Bits lays the list out as a flex column: rows keep their height and
       the list scrolls, rather than every row shrinking to fit */
    flex-shrink: 0;
    padding: var(--space-1) var(--space-3);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    cursor: pointer;
  }
  :global(.ui-suggest [data-combobox-item][data-highlighted]) {
    background: var(--panel-2);
  }
  /* A row with more than its value: a row tile, the name over a
     quieter line of what it stands for, and which library it came from */
  :global(.ui-suggest [data-combobox-item].rich) {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
  :global(.ui-suggest .text) {
    display: flex;
    flex-direction: column;
    min-width: 0;
    flex: 1;
  }
  :global(.ui-suggest .name),
  :global(.ui-suggest .detail) {
    overflow: hidden;
    text-overflow: ellipsis;
  }
  :global(.ui-suggest .detail) {
    font-family: var(--font-sans);
    color: var(--muted);
    font-size: 0.75rem;
  }
  :global(.ui-suggest .badge) {
    flex: none;
    color: var(--muted);
    font-size: 0.7rem;
  }
</style>
