<script lang="ts">
  import Box from '../ui/Box.svelte'
  import SearchField from '../ui/SearchField.svelte'
  import { api } from '../api'
  import { matchWords } from '../matchWords'
  import { resource } from '../resource.svelte'
  import LoadState from '../ui/LoadState.svelte'
  import Panel from '../Panel.svelte'
  import PageHeader from '../ui/PageHeader.svelte'
  import SchemaNode, { type SchemaValue } from '../schema/SchemaNode.svelte'

  let filter = $state('')

  // The schema the running server validates against: it changes only with
  // the server, whose restart raises the epoch and reads it again
  const read = resource(() => api.getSchema() as Promise<SchemaValue>, {
    watch: [],
  })
  const schema = $derived(read.data ?? null)

  // The raw JSON link is the schema already read, as a blob: a plain link to
  // /api/schema carries no Authorization header, so a server with a token
  // refuses it
  let raw = $state('')
  $effect(() => {
    if (!schema) return
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(schema, null, 2)], {
        type: 'application/json',
      }),
    )
    raw = url
    return () => {
      raw = ''
      URL.revokeObjectURL(url)
    }
  })

  const definitions = $derived(
    Object.entries(schema?.$defs ?? {}) as [string, SchemaValue][],
  )
  const shownDefinitions = $derived(
    definitions.filter(([name]) => matchWords(filter, name)),
  )
</script>

<PageHeader title="Schema">
  {#snippet actions()}{#if raw}<a
        class="link"
        href={raw}
        target="_blank"
        rel="noopener"
      >
        raw JSON
      </a>{/if}{/snippet}
</PageHeader>

<LoadState of={read} label="the schema" />

{#if schema}
  <p class="muted intro">
    {schema.description} This is the schema the running server validates against —
    it also powers completion and hover documentation in the JSON editor views.
  </p>

  <Panel title="Document root">
    <SchemaNode name="workflow" node={schema} root={schema} open />
  </Panel>

  <div class="defshead">
    <h2>Definitions</h2>
    <SearchField
      label="filter…"
      class="filter"
      placeholder="filter…"
      bind:value={filter}
    />
  </div>
  {#each shownDefinitions as [name, definition] (name)}
    <div class="def" id={'def-' + name}>
      <Box>
        <SchemaNode {name} node={definition} root={schema} />
      </Box>
    </div>
  {:else}
    <p class="muted">No definition matches "{filter}".</p>
  {/each}
{/if}

<style>
  .intro {
    max-width: 80ch;
  }
  .defshead {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2) var(--space-4);
  }
  .defshead h2 {
    flex: 1;
  }
  .defshead > :global(.filter) {
    flex: 0 1 20rem;
  }
  /* A jump lands clear of the header */
  .def {
    scroll-margin-top: 4rem;
  }
</style>
