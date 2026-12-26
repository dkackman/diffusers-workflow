<script lang="ts">
  // A folder's name being edited in its own row: Enter or leaving the field
  // keeps it, Escape does not. A name it cannot take is said under the
  // field, which stays until it is fixed or left
  import { onMount } from 'svelte'

  let {
    name,
    refuse,
    ondone,
  }: {
    name: string
    /** Why it cannot be called that, or null */
    refuse: (name: string) => string | null
    /** The new name, or null when it stays as it was. Called once */
    ondone: (name: string | null) => void
  } = $props()

  // the name it opened with: a listing landing mid-edit keeps what was typed
  // svelte-ignore state_referenced_locally
  let draft = $state(name)
  let error = $state<string | null>(null)
  let input: HTMLInputElement
  let done = false

  onMount(() => {
    input.focus()
    input.select()
  })

  function finish(to: string | null) {
    if (done) return
    done = true
    ondone(to === name ? null : to)
  }
  function onkeydown(e: KeyboardEvent) {
    if (e.key === 'Escape') finish(null)
    else if (e.key === 'Enter') {
      e.preventDefault()
      error = refuse(draft.trim())
      if (!error) finish(draft.trim())
    } else error = null
  }
  const onblur = () => finish(refuse(draft.trim()) ? null : draft.trim())
</script>

<div class="naming">
  <input
    bind:this={input}
    bind:value={draft}
    aria-label="folder name"
    aria-invalid={!!error}
    {onkeydown}
    {onblur}
  />
  {#if error}<span class="muted error" role="alert">{error}</span>{/if}
</div>

<style>
  .naming {
    flex: 1;
    min-width: 0;
    padding: var(--space-1) var(--space-3) var(--space-1) 0;
  }
  input {
    width: 100%;
    font-family: var(--font-mono);
    font-size: var(--t-sm);
  }
  .error {
    font-family: var(--font-sans);
    font-size: var(--t-xs);
  }
</style>
