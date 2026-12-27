<script lang="ts">
  // A file's reference, the text a workflow argument takes, copied by a
  // press: built by references.ts, never spelled here
  import { CodeSnippet } from 'carbon-components-svelte'
  import { reference, type ASSET, type OUTPUT } from '../references'

  let { prefix, name }: { prefix: typeof OUTPUT | typeof ASSET; name: string } =
    $props()

  const text = $derived(reference(prefix, name))
</script>

<CodeSnippet
  type="inline"
  code={text}
  title={text}
  copyLabel="Copy the reference a workflow argument takes"
/>
