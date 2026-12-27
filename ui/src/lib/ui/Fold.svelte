<script lang="ts">
  import type { Snippet } from 'svelte'
  import { ChevronRight } from '@lucide/svelte'
  import {
    Collapsible,
    CollapsibleContent,
    CollapsibleTrigger,
  } from '../kit/collapsible'

  // A line that opens on what it sums up
  let {
    summary,
    heading,
    open = $bindable(false),
    class: extra = '',
    children,
    ...rest
  }: {
    summary?: string
    /** The line, when it holds more than words */
    heading?: Snippet
    open?: boolean
    class?: string
    children: Snippet
  } & { 'data-testid'?: string } = $props()
</script>

<Collapsible bind:open class={extra} data-fold="" {...rest}>
  <CollapsibleTrigger
    class="group hover:text-foreground focus-visible:ring-ring/50 -mx-1 flex max-w-full items-center gap-1 rounded-md px-1 py-0.5 text-left text-sm font-medium outline-none focus-visible:ring-3"
  >
    <ChevronRight
      size={14}
      class="text-muted-foreground transition-transform group-data-[state=open]:rotate-90"
    />
    <span class="min-w-0">
      {#if heading}{@render heading()}{:else}{summary}{/if}
    </span>
  </CollapsibleTrigger>
  <CollapsibleContent hiddenUntilFound class="pt-2 pl-4.5">
    {@render children()}
  </CollapsibleContent>
</Collapsible>
