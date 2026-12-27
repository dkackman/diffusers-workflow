<script module lang="ts">
  export type NoticeKind = 'error' | 'warning' | 'info' | 'success'
</script>

<script lang="ts">
  import type { Snippet } from 'svelte'
  import type { HTMLAttributes } from 'svelte/elements'
  import { CircleCheck, CircleX, Info, TriangleAlert, X } from '@lucide/svelte'
  import IconButton from './IconButton.svelte'

  // The one inline notice: a line of what happened, tinted by what it is,
  // with what to do about it. It stays until what it says is over; with
  // `onclose` the reader can put it away
  let {
    kind = 'info',
    title = '',
    heading,
    subtitle,
    actions,
    children,
    onclose,
    closeLabel = 'dismiss',
    class: extra,
    ...rest
  }: {
    kind?: NoticeKind
    title?: string
    /** The title, when it holds more than words */
    heading?: Snippet
    subtitle?: string
    /** Buttons, at the line's far end */
    actions?: Snippet
    children?: Snippet
    onclose?: () => void
    closeLabel?: string
  } & Omit<HTMLAttributes<HTMLDivElement>, 'title' | 'children'> = $props()

  const LOOK = {
    error: {
      icon: CircleX,
      tint: 'border-destructive/30 bg-destructive/5',
      ink: 'text-destructive',
    },
    warning: {
      icon: TriangleAlert,
      tint: 'border-warning/30 bg-warning/8',
      ink: 'text-warning',
    },
    info: { icon: Info, tint: 'bg-muted/50', ink: 'text-muted-foreground' },
    success: {
      icon: CircleCheck,
      tint: 'border-success/30 bg-success/5',
      ink: 'text-success',
    },
  }
  const look = $derived(LOOK[kind])
  const Icon = $derived(look.icon)
</script>

<div
  data-slot="notice"
  data-kind={kind}
  class={[
    'flex flex-wrap items-center gap-x-2.5 gap-y-1.5 rounded-lg border px-3 py-1.5 text-sm',
    look.tint,
    extra,
  ]}
  {...rest}
>
  <Icon size={16} class="{look.ink} my-1.5 self-start" />
  <div class="min-w-48 flex-1 py-1 wrap-anywhere">
    {#if heading || title}
      <span class="font-medium" data-slot="notice-title">
        {#if heading}{@render heading()}{:else}{title}{/if}
      </span>
    {/if}
    {#if subtitle}<span class="text-muted-foreground">{subtitle}</span>{/if}
    {@render children?.()}
  </div>
  {#if actions || onclose}
    <div class="flex flex-wrap items-center gap-1.5">
      {@render actions?.()}
      {#if onclose}
        <IconButton icon={X} label={closeLabel} onclick={onclose} />
      {/if}
    </div>
  {/if}
</div>
