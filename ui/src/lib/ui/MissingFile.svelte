<script lang="ts">
  import IconButton from './IconButton.svelte'
  // What a page says under its header when the link's open= names a file
  // its view does not list: missingFile.svelte.ts's `missing`, until
  // dismissed
  import X from '@lucide/svelte/icons/x'

  let { leaf, ondismiss }: { leaf: string | null; ondismiss: () => void } =
    $props()
</script>

{#if leaf}
  <p class="hint missing">
    {leaf} is not in this view any more.
    <IconButton icon={X} label="Dismiss" onclick={ondismiss} />
  </p>
{/if}
