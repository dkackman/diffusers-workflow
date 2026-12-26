<script lang="ts">
  // One row of the sidebar that goes to a page: icon and label, the icon
  // alone on the collapsed rail
  import type { Component } from 'svelte'

  let {
    href,
    icon: Icon,
    label,
    current,
    collapsed,
    nested = false,
  }: {
    href: string
    icon: Component<{ size: number }>
    label: string
    current: boolean
    collapsed: boolean
    /** Under a workspace's guide line */
    nested?: boolean
  } = $props()
</script>

<a
  class={['plain item', { nested, collapsed }]}
  {href}
  aria-current={current ? 'page' : undefined}
  title={label}
>
  <Icon size={15} />{#if !collapsed}<span class="label">{label}</span>{/if}
</a>

<style>
  .item {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    padding: var(--space-1) var(--space-4) var(--space-1)
      calc(var(--space-4) + var(--space-2));
    min-height: 1.95rem;
    color: var(--muted);
    border-left: 2px solid transparent;
  }
  .item.nested {
    padding-left: var(--space-3);
    /* its rail over the guide line */
    position: relative;
    left: -1px;
  }
  .item.collapsed {
    padding: var(--space-2) 0;
    left: 0;
    justify-content: center;
  }
  .item:hover {
    color: var(--ink);
    background: var(--panel-2);
  }
  .item[aria-current='page'] {
    color: var(--ink);
    border-left-color: var(--select);
    background: color-mix(in srgb, var(--select) 16%, transparent);
    font-weight: 600;
  }
</style>
