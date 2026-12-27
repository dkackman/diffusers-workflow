<script lang="ts">
  import {
    Button,
    Kbd,
    ListItem,
    OrderedList,
    Tile,
  } from 'carbon-components-svelte'
  // The introduction a newcomer sees on the Overview of any workspace, until
  // "Got it" in this browser. Storage that throws just means it shows again
  // next load: firstRun.ts keeps it hidden for the session
  import { tick } from 'svelte'
  import {
    dismissFirstRun,
    firstRunDismissed,
    type FirstRunLink,
  } from './firstRun'

  let { link }: { link: FirstRunLink } = $props()

  let dismissed = $state(firstRunDismissed())

  // The button leaves with the card: focus goes to the page's h1 (focusable
  // by script, as PageHeader makes it) rather than falling to the body
  async function dismiss() {
    dismissed = true
    dismissFirstRun()
    await tick()
    document
      .querySelector<HTMLElement>('main h1, h1')
      ?.focus({ preventScroll: true })
  }
</script>

{#if !dismissed}
  <Tile role="region" class="firstrun" aria-labelledby="firstrun-title">
    <h2 id="firstrun-title">New here? Make your first picture</h2>
    <p>
      dw runs image, video and audio workflows on this server's GPU. Pick a
      workflow, press Run, and what it makes lands in the Gallery.
    </p>
    <div class="steps">
      <OrderedList>
        <ListItem>
          Open text-to-image. It uses a small model that needs no Hugging Face
          login.
        </ListItem>
        <ListItem>Type a prompt and press Run.</ListItem>
        <ListItem>
          Watch the job, then find the picture in the Gallery.
        </ListItem>
        <ListItem>
          On the finished job's page, Make a better one opens the same prompt on
          the model this server prefers.
        </ListItem>
      </OrderedList>
    </div>
    <div class="actions">
      <Button kind="primary" size="small" href={link.href}>{link.label}</Button>
      <span class="muted">Press <Kbd>?</Kbd> for keyboard shortcuts.</span>
      <span class="flex"></span>
      <Button
        kind="tertiary"
        size="small"
        aria-label="Got it, dismiss this introduction"
        onclick={dismiss}
      >
        Got it
      </Button>
    </div>
  </Tile>
{/if}

<style>
  .steps {
    margin: var(--cds-spacing-05) 0;
    /* Carbon hangs the numbers to the left of the list */
    padding-left: var(--cds-spacing-06);
  }
  .actions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--cds-spacing-04);
  }
</style>
