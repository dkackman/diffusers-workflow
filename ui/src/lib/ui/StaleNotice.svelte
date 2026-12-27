<script lang="ts">
  import Notice from './Notice.svelte'
  import { NotificationActionButton } from 'carbon-components-svelte'

  // A write the server refused because what it holds moved since the page
  // read it (a 412 or 409 `stale_write`): Reload drops the edit for the
  // server's copy, Overwrite writes it over that copy anyway
  let {
    what,
    onreload,
    onoverwrite,
  }: { what: string; onreload: () => void; onoverwrite: () => void } = $props()
</script>

<Notice
  kind="warning"
  role="alert"
  title="{what} changed since you opened it, in another tab or by an agent."
>
  {#snippet actions()}
    <NotificationActionButton onclick={onreload}>
      Reload
    </NotificationActionButton>
    <NotificationActionButton onclick={onoverwrite}>
      Overwrite
    </NotificationActionButton>
  {/snippet}
</Notice>
