<script lang="ts">
  import * as AlertDialog from '../kit/alert-dialog'
  import { confirmState, resolveChoice } from '../confirm.svelte'
  import { holdLayer, portalTarget } from './layers.svelte'
  import TextField from './TextField.svelte'

  const portal = portalTarget(() => confirmState.open)
  let field = $state<HTMLInputElement | null>(null)

  $effect(() => {
    if (confirmState.open) return holdLayer()
  })

  // A name dialog's field: why the name will not do, or null
  const invalid = $derived(
    confirmState.input
      ? confirmState.input.validate(confirmState.input.value)
      : null,
  )
  // A name dialog starts in its field, the text selected to type over
  $effect(() => {
    if (!field) return
    field.focus()
    field.select()
  })

  function enter(event: KeyboardEvent) {
    if (event.key !== 'Enter') return
    event.preventDefault()
    if (!invalid) resolveChoice('confirm')
  }
</script>

<!-- Escape and an outside click answer null (Bits reports each as
     onOpenChange(false)); the choice whose value is 'cancel' answers
     'cancel'. Any other choice answers its own value; a name dialog's
     confirm is disabled while its name does not validate. `open` is bound
     so Bits reads it back after a dismissal: with another dialog queued it
     is still true, and the dialog stays up for the next question. -->
<AlertDialog.Root
  bind:open={
    () => confirmState.open,
    (open) => {
      if (!open) resolveChoice(null)
    }
  }
>
  <AlertDialog.Content
    portalProps={{ to: portal.to }}
    class="data-[size=default]:max-w-[calc(100%-2rem)] data-[size=default]:sm:max-w-md"
    interactOutsideBehavior="close"
    onOpenAutoFocus={(e) => {
      if (confirmState.input) e.preventDefault()
    }}
  >
    <AlertDialog.Header class="place-items-start text-left">
      <AlertDialog.Title class="wrap-anywhere">
        {confirmState.title}
      </AlertDialog.Title>
      <AlertDialog.Description
        class="text-left wrap-anywhere whitespace-pre-line"
      >
        {confirmState.message}
      </AlertDialog.Description>
    </AlertDialog.Header>
    {#if confirmState.input}
      {#key confirmState.input}
        <TextField
          label={confirmState.input.label}
          spellcheck="false"
          autocomplete="off"
          class="font-mono"
          bind:ref={field}
          bind:value={confirmState.input.value}
          error={invalid}
          onkeydown={enter}
        />
      {/key}
    {/if}
    <AlertDialog.Footer class="flex-wrap py-3">
      {#each confirmState.choices as choice, i (choice.value)}
        {#if choice.value === 'cancel'}
          <AlertDialog.Cancel title={choice.title}>
            {choice.label}
          </AlertDialog.Cancel>
        {:else}
          <AlertDialog.Action
            variant={choice.danger
              ? 'destructive'
              : i === confirmState.choices.length - 1
                ? 'default'
                : 'secondary'}
            title={choice.title}
            disabled={!!invalid}
            onclick={() => resolveChoice(choice.value)}
          >
            {choice.label}
          </AlertDialog.Action>
        {/if}
      {/each}
    </AlertDialog.Footer>
  </AlertDialog.Content>
</AlertDialog.Root>
