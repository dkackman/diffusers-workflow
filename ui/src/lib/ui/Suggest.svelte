<script lang="ts">
  import type { ComponentProps } from 'svelte'
  import { Badge } from '../kit/badge'
  import * as Popover from '../kit/popover'
  import { portalTarget } from './layers.svelte'
  import OutputTile from './OutputTile.svelte'
  import type { SuggestItem } from './suggest'
  import { matchWords } from '../matchWords'
  import TextField from './TextField.svelte'

  // Free text with suggestions, as a <datalist> offered: what is typed is
  // the value, and a suggestion is an offer that replaces it when chosen.
  // Nothing matching, nothing shown. A field and a list of its own, not
  // Bits' Combobox: that one is a select, which takes its highlighted row on
  // Enter and would deselect a row taken twice
  const uid = $props.id()
  let {
    value = $bindable(''),
    suggestions = [],
    complete = undefined,
    openOnFocus = false,
    onchange = undefined,
    oninput = undefined,
    id = uid,
    label,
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
    label?: string
  } & Omit<
    ComponentProps<typeof TextField>,
    'value' | 'onchange' | 'oninput' | 'id' | 'label'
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
  const portal = portalTarget(() => open)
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

<TextField
  {...rest}
  {id}
  {label}
  bind:ref={field}
  bind:value
  role="combobox"
  autocomplete="off"
  aria-autocomplete="list"
  aria-haspopup="listbox"
  aria-expanded={open}
  aria-controls={open ? `menu-${id}` : undefined}
  aria-activedescendant={open && at >= 0 ? optionId(at) : undefined}
  oninput={(e) => {
    show(true)
    oninput?.(e.currentTarget.value)
  }}
  onfocus={() => openOnFocus && show(true)}
  onblur={() => show(false)}
  {onkeydown}
  onchange={(e) => onchange?.(e.currentTarget.value)}
/>
<Popover.Root {open}>
  <Popover.Content
    portalProps={{ to: portal.to }}
    customAnchor={field}
    align="start"
    trapFocus={false}
    onOpenAutoFocus={(e) => e.preventDefault()}
    onCloseAutoFocus={(e) => e.preventDefault()}
    interactOutsideBehavior="ignore"
    escapeKeydownBehavior="ignore"
    class="w-(--bits-popover-anchor-width) max-w-[90vw] min-w-48 p-1"
  >
    <div
      id="menu-{id}"
      role="listbox"
      aria-label="suggestions"
      class="max-h-55 overflow-y-auto"
    >
      {#each shown as item, i (item.value)}
        <!-- the press must not take focus from the field, or its blur would
             shut the list before the click lands; the field has the keys -->
        <button
          type="button"
          tabindex="-1"
          id={optionId(i)}
          role="option"
          aria-selected={i === at}
          class={[
            'hover:bg-accent flex w-full cursor-pointer items-center gap-2 rounded-md px-1.5 py-1 text-left',
            i === at && 'bg-accent',
          ]}
          onmousedown={(e) => e.preventDefault()}
          onclick={() => take(item)}
          {@attach (row: HTMLElement) => {
            if (i === at) row.scrollIntoView?.({ block: 'nearest' })
          }}
        >
          {#if item.media}
            <OutputTile file={item.media} size="row" caption="none" alt="" />
          {/if}
          <span class="min-w-0 flex-1">
            <span class="block truncate font-mono text-xs">
              {item.label ?? item.value}
            </span>
            {#if item.detail}
              <span class="text-muted-foreground block truncate text-xs">
                {item.detail}
              </span>
            {/if}
          </span>
          {#if item.badge}<Badge variant="secondary">{item.badge}</Badge>{/if}
        </button>
      {/each}
    </div>
  </Popover.Content>
</Popover.Root>
