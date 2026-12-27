<script lang="ts">
  // A list row whose request the agent proposes to close: it waits on the
  // user (the request page's Close or Keep open), so it takes attention's
  // colour
  import { Tag } from 'carbon-components-svelte'
</script>

<div
  title="The agent proposes to close this request: open it to close or keep it open"
>
  <Tag size="sm" type="magenta" data-testid="close-proposed-tag">
    close proposed
  </Tag>
</div>
