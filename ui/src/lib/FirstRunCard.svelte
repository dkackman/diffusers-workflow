<script lang="ts">
  import { Button } from './kit/button'
  import Box from './ui/Box.svelte'
  import { Kbd } from './kit/kbd'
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
  <Box role="region" class="firstrun" aria-labelledby="firstrun-title">
    <h2 id="firstrun-title" class="mb-1">New here? Make your first picture</h2>
    <p>
      dw runs image, video and audio workflows on this server's GPU. Pick a
      workflow, press Run, and what it makes lands in the Gallery.
    </p>
    <ol class="text-muted-foreground my-3 list-decimal space-y-1 pl-5">
      <li>
        Open text-to-image. It uses a small model that needs no Hugging Face
        login.
      </li>
      <li>Type a prompt and press Run.</li>
      <li>Watch the job, then find the picture in the Gallery.</li>
      <li>
        On the finished job's page, Make a better one opens the same prompt on
        the model this server prefers.
      </li>
    </ol>
    <div class="flex flex-wrap items-center gap-2">
      <Button size="sm" href={link.href}>{link.label}</Button>
      <span class="muted">Press <Kbd>?</Kbd> for keyboard shortcuts.</span>
      <span class="flex-1"></span>
      <Button
        variant="outline"
        size="sm"
        aria-label="Got it, dismiss this introduction"
        onclick={dismiss}
      >
        Got it
      </Button>
    </div>
  </Box>
{/if}
