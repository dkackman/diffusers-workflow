<script lang="ts" module>
  // "last used" is when a dw job that named the repo last started
  // (last_job_use, #1445). A repo no job has used since tracking began falls
  // back to the files' atime, labelled "(disk)" because copies and backups
  // bump it too
  export const LAST_USED_TIP =
    'When a dw job that named this repo last started. A muted "(disk)" date ' +
    "means no dw job has used it since tracking began, and is the files' " +
    'last access time instead'
  const DW_USE_TIP = 'the last time a dw job that named this repo started'
  const DISK_FALLBACK_TIP =
    'No dw job has used this repo since tracking began. ' +
    "Date is the files' last access time, which copies and backups also bump."
</script>

<script lang="ts">
  import * as Table from './kit/table'
  import Time from './ui/Time.svelte'

  let {
    lastJobUse,
    lastAccessed,
    class: extra = '',
  }: {
    lastJobUse: number | null
    lastAccessed: number | null
    class?: string
  } = $props()
</script>

{#if lastJobUse != null}
  <Table.Cell class="num lastused {extra}" title={DW_USE_TIP}>
    <Time at={lastJobUse} mode="day" title={DW_USE_TIP} />
  </Table.Cell>
{:else if lastAccessed != null}
  <Table.Cell class="num muted lastused {extra}" title={DISK_FALLBACK_TIP}>
    <Time at={lastAccessed} mode="day" title={DISK_FALLBACK_TIP} /> (disk)
  </Table.Cell>
{:else}
  <Table.Cell class="num muted lastused {extra}">—</Table.Cell>
{/if}
