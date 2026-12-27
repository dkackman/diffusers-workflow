<script lang="ts">
  import type { ComponentProps } from 'svelte'
  import {
    ListBoxMenu,
    ListBoxMenuItem,
    Tag,
    TextInput,
  } from 'carbon-components-svelte'
  import OutputTile from './OutputTile.svelte'
  import type { SuggestItem } from './suggest'
  import { matchWords } from '../matchWords'

  // Free text with suggestions, as a <datalist> offered: what is typed is
  // the value, and a suggestion is an offer that replaces it when chosen.
  // Nothing matching, nothing shown. Carbon's field and list, not its
  // ComboBox: that one is a select, which keeps Ctrl+Enter and Ctrl+S from
  // the page and clears the text on Escape
  const uid = $props.id()
  let {
    value = $bindable(''),
    suggestions = [],
    complete = undefined,
    openOnFocus = false,
    onchange = undefined,
    oninput = undefined,
    id = uid,
    labelText,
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
    id?: string
    labelText?: string
  } & Omit<
    ComponentProps<TextInput>,
    'value' | 'onchange' | 'oninput' | 'id' | 'labelText'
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

  let field = $state<HTMLInputElement | null>(null)
  let wanted = $state(false)
  const shown = $derived(matching(value ?? ''))
  const open = $derived(wanted && shown.length > 0)
  // The row the arrows are on; none until one is pressed, so Enter keeps
  // the typed text unless the user went to a row
  let at = $state(-1)
  const optionId = (i: number) => `${id}-option-${i}`

  function show(next: boolean) {
    wanted = next
    at = -1
  }
  function take(item: SuggestItem) {
    value = item.value
    at = -1
    if (item.continues) {
      // A prefix: still typing, so a draft rather than a commit, and the
      // list carries on with what that prefix offers
      oninput?.(item.value)
      return
    }
    wanted = false
    onchange?.(item.value)
  }

  function onkeydown(e: KeyboardEvent) {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      // An empty field lists what it can start - the reference prefixes -
      // when asked, rather than on focus
      if (!shown.length) return
      e.preventDefault()
      const step = e.key === 'ArrowDown' ? 1 : -1
      const from = open ? at : -1
      wanted = true
      at =
        from < 0 && step < 0
          ? shown.length - 1
          : (from + step + shown.length) % shown.length
    } else if (e.key === 'Escape') {
      if (open) e.stopPropagation()
      show(false)
    } else if (e.key === 'Enter') {
      e.preventDefault()
      const row = open ? shown[at] : undefined
      if (row && !e.ctrlKey && !e.metaKey) return take(row)
      // Ctrl/Cmd+Enter (validate & run) still reaches the page, with the
      // typed text
      show(false)
      onchange?.(field?.value ?? value)
    }
  }
</script>

<TextInput
  {...rest}
  {id}
  {labelText}
  hideLabel={!labelText}
  bind:ref={field}
  bind:value
  role="combobox"
  autocomplete="off"
  aria-autocomplete="list"
  aria-haspopup="listbox"
  aria-expanded={open}
  aria-controls={open ? `menu-${id}` : undefined}
  aria-activedescendant={open && at >= 0 ? optionId(at) : undefined}
  oninput={(e: Event) => {
    show(true)
    oninput?.((e.currentTarget as HTMLInputElement).value)
  }}
  onfocus={() => openOnFocus && show(true)}
  onblur={() => show(false)}
  {onkeydown}
  onchange={(e: Event) =>
    onchange?.((e.currentTarget as HTMLInputElement).value)}
/>
{#if open}
  <ListBoxMenu
    {id}
    portal
    open
    anchor={field}
    style="max-height: 13.75rem"
    highlightedId={at >= 0 ? optionId(at) : undefined}
    aria-label="suggestions"
  >
    {#each shown as item, i (item.value)}
      <!-- the press must not take focus from the field, or its blur would
           shut the list before the click lands -->
      <ListBoxMenuItem
        id={optionId(i)}
        on:mousedown={(e: MouseEvent) => e.preventDefault()}
        on:click={() => take(item)}
      >
        <span class="row">
          {#if item.media}
            <OutputTile file={item.media} size="row" caption="none" alt="" />
          {/if}
          <span class="name">{item.label ?? item.value}</span>
          {#if item.detail}<span class="muted">{item.detail}</span>{/if}
          {#if item.badge}<Tag size="sm">{item.badge}</Tag>{/if}
        </span>
      </ListBoxMenuItem>
    {/each}
  </ListBoxMenu>
{/if}

<style>
  .row {
    display: flex;
    align-items: center;
    gap: var(--cds-spacing-03);
  }
  .name {
    font-family: var(--cds-code-01-font-family);
  }
</style>
