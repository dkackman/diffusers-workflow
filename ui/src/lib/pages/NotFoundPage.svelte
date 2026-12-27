<script lang="ts">
  import { Link } from 'carbon-components-svelte'
  import { route } from '../router.svelte'
  import PageHeader from '../ui/PageHeader.svelte'
  import { wsHref } from '../routes'
  import { workspace } from '../workspace.svelte'

  const path = $derived(route.view.kind === 'missing' ? route.view.path : '')
</script>

<PageHeader title="Page not found" />
<p>There is no page at <code>{path}</code>.</p>
<p>
  <Link inline href={wsHref(workspace.current, 'overview')}>
    Go to the overview
  </Link>
</p>
