<script lang="ts">
  import { Button, FormHelperText } from 'carbon-components-svelte'
  // What a page says under its header when the link's open= names a file
  // its view does not list: missingFile.svelte.ts's `missing`, until
  // dismissed
  import Close from 'carbon-icons-svelte/lib/Close.svelte'

  let { leaf, ondismiss }: { leaf: string | null; ondismiss: () => void } =
    $props()
</script>

{#if leaf}
  <FormHelperText class="missing">
    {leaf} is not in this view any more.
    <Button
      kind="ghost"
      size="small"
      icon={Close}
      iconDescription="Dismiss"
      onclick={ondismiss}
    />
  </FormHelperText>
{/if}
