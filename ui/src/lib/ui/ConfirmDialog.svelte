<script lang="ts">
  import {
    Button,
    ComposedModal,
    ModalBody,
    ModalFooter,
    ModalHeader,
    Portal,
    TextInput,
  } from 'carbon-components-svelte'
  import { confirmState, resolveChoice } from '../confirm.svelte'
  import { holdLayer, portalTarget } from './layers.svelte'

  const portal = portalTarget(() => confirmState.open)

  $effect(() => {
    if (confirmState.open) return holdLayer()
  })
  // Out of the page once Carbon has slid it away and given focus back
  let mounted = $state(false)
  $effect.pre(() => {
    if (confirmState.open) mounted = true
  })

  // A name dialog's field: why the name will not do, or null
  const invalid = $derived(
    confirmState.input
      ? confirmState.input.validate(confirmState.input.value)
      : null,
  )

  function enter(event: KeyboardEvent) {
    if (event.key !== 'Enter') return
    event.preventDefault()
    if (!invalid) resolveChoice('confirm')
  }
</script>

<!-- Escape, the close button and an outside click answer null; the choice
     whose value is 'cancel' answers 'cancel'. Any other choice answers its
     own value; a name dialog's confirm is disabled while its name does not
     validate. `close` is refused and the answer given instead: with another
     dialog queued it is still open, and stays up for the next question.
     Focus starts on Cancel, or in a name dialog's field, its text selected to
     type over -->
{#if mounted}
  <Portal target={portal.to}>
    <ComposedModal
      open={confirmState.open}
      size="sm"
      alert
      danger={confirmState.choices.some((c) => c.danger)}
      preventCloseOnClickOutside={false}
      on:close={(event) => {
        if (event.detail.trigger === 'programmatic') return
        event.preventDefault()
        resolveChoice(null)
      }}
      on:transitionend={({ detail }) => {
        if (!detail.open) mounted = false
      }}
    >
      <ModalHeader title={confirmState.title} />
      <ModalBody hasForm={!!confirmState.input}>
        <p class="message">{confirmState.message}</p>
        {#if confirmState.input}
          {#key confirmState.input}
            <TextInput
              labelText={confirmState.input.label}
              spellcheck="false"
              autocomplete="off"
              selectTextOnFocus
              data-modal-primary-focus
              bind:value={confirmState.input.value}
              invalid={!!invalid}
              invalidText={invalid ?? ''}
              onkeydown={enter}
            />
          {/key}
        {/if}
      </ModalBody>
      <ModalFooter>
        {#each confirmState.choices as choice, i (choice.value)}
          {#if choice.value === 'cancel'}
            <Button
              kind="secondary"
              title={choice.title}
              data-modal-primary-focus={confirmState.input ? undefined : ''}
              onclick={() => resolveChoice('cancel')}
            >
              {choice.label}
            </Button>
          {:else}
            <Button
              kind={choice.danger
                ? 'danger'
                : i === confirmState.choices.length - 1
                  ? 'primary'
                  : 'secondary'}
              title={choice.title}
              disabled={!!invalid}
              onclick={() => resolveChoice(choice.value)}
            >
              {choice.label}
            </Button>
          {/if}
        {/each}
      </ModalFooter>
    </ComposedModal>
  </Portal>
{/if}

<style>
  .message {
    margin: 0 0 var(--cds-spacing-05);
    white-space: pre-line;
  }
</style>
