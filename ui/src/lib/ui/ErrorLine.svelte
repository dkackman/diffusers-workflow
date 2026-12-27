<script lang="ts">
  // A failure shown inline: the described title in plain words, what to do
  // about it, and the engine's own text folded behind Details
  import Notice from './Notice.svelte'
  import {} from 'carbon-components-svelte'
  import { describeError } from '../apiErrors'
  import Details from './Details.svelte'

  let { error, doing }: { error: unknown; doing?: string } = $props()

  const described = $derived(describeError(error))
</script>

<Notice
  fullWidth={false}
  kind="error"
  role="alert"
  title={doing ? `Couldn't ${doing}: ${described.title}` : described.title}
  subtitle={described.remedy}
>
  <Details summary="Engine detail" detail={described.detail ?? ''} />
</Notice>
