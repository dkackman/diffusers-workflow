<script lang="ts">
  // A file's reference, the text a workflow argument takes, copied by a
  // press: built by references.ts, never spelled here
  import CopyButton from './CopyButton.svelte'
  import { reference, type ASSET, type OUTPUT } from '../references'

  let { prefix, name }: { prefix: typeof OUTPUT | typeof ASSET; name: string } =
    $props()

  const text = $derived(reference(prefix, name))
</script>

<span
  class="bg-muted inline-flex max-w-full items-center gap-0.5 rounded-md pl-2"
  title={text}
>
  <code class="min-w-0 truncate text-xs">{text}</code>
  <CopyButton {text} label="Copy the reference a workflow argument takes" />
</span>
