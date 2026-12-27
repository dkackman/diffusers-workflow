<script lang="ts">
  import { Button, TextArea } from 'carbon-components-svelte'
  import Suggest from '../ui/Suggest.svelte'
  import Maximize from 'carbon-icons-svelte/lib/Maximize.svelte'
  import Minimize from 'carbon-icons-svelte/lib/Minimize.svelte'
  import { isLongText } from '../editor'
  import { promptLibrary } from '../promptlib.svelte'
  import { promptChoices } from '../refcomplete.svelte'
  import type { SuggestItem } from '../ui/suggest'

  let {
    id,
    value,
    placeholder = '',
    refStyle = false,
    suggestions = [],
    complete = undefined,
    title = '',
    alwaysExpandable = false,
    onchange,
    oninput = undefined,
    onpromptpick = undefined,
  }: {
    id: string
    value: string
    placeholder?: string
    refStyle?: boolean
    suggestions?: readonly string[]
    /** Library rows once a reference prefix is typed (see Suggest) */
    complete?: (text: string) => SuggestItem[] | null
    title?: string
    /** Offer the expand affordance even while the text is still short -
     * for fields that exist to hold documents (prompts). */
    alwaysExpandable?: boolean
    onchange: (raw: string) => void
    oninput?: (raw: string) => void
    /** When set, the expanded view offers the stored-prompt picker. */
    onpromptpick?: (name: string) => void
  } = $props()

  let expanded = $state(false)

  // The affordance appears when there is (or will be) a document here:
  // the value is long, the default it falls back to is long, or the
  // field is one the user writes prose into
  const expandable = $derived(
    alwaysExpandable || isLongText(value) || isLongText(placeholder),
  )

  // Expanding flows straight into typing
  let area = $state<HTMLTextAreaElement | null>(null)
  $effect(() => area?.focus())
</script>

<div class={['text', { open: expanded }]}>
  <div class="field">
    {#if expanded}
      <TextArea
        {id}
        class={refStyle ? 'mono' : undefined}
        {title}
        {placeholder}
        spellcheck="true"
        grow
        rows={8}
        bind:ref={area}
        {value}
        oninput={(e) => oninput?.(e.currentTarget.value)}
        onchange={(e) => onchange(e.currentTarget.value)}
      />
      {#if onpromptpick && promptLibrary.names?.length}
        <!-- Searched by name, text and tags, each row showing the prompt's
             first line: a long library is found by what it says -->
        <Suggest
          id="{id}-promptpick"
          size="sm"
          placeholder="use a stored prompt…"
          title="replace this text with a stored prompt from the library"
          aria-label="search the stored prompts"
          complete={promptChoices}
          openOnFocus
          onchange={(name) => {
            if (!promptLibrary.names?.includes(name)) return
            onpromptpick(name)
            expanded = false
          }}
        />
      {/if}
    {:else}
      <Suggest
        {id}
        class={refStyle ? 'mono' : undefined}
        {suggestions}
        {complete}
        {title}
        {placeholder}
        {value}
        {oninput}
        {onchange}
      />
    {/if}
  </div>
  {#if expanded || expandable}
    <Button
      kind="ghost"
      size="field"
      icon={expanded ? Minimize : Maximize}
      iconDescription={expanded
        ? 'collapse to one line'
        : 'expand to edit as a document'}
      onclick={() => (expanded = !expanded)}
    />
  {/if}
</div>

<style>
  .text {
    display: flex;
    gap: var(--cds-spacing-01);
    min-width: 0;
  }
  .field {
    flex: 1;
    min-width: 0;
    display: grid;
    gap: var(--cds-spacing-03);
  }
</style>
