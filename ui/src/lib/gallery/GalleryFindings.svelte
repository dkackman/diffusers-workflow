<script lang="ts">
  import { Tag } from 'carbon-components-svelte'
  import WarningAlt from 'carbon-icons-svelte/lib/WarningAlt.svelte'
  import type { LevelFinding } from '../types'
  import ErrorLine from '../ui/ErrorLine.svelte'
  import {
    formatAt,
    measuredLine,
    warnFirst,
    type AssessState,
  } from './assess.svelte'

  // The detail panel's Findings: the level findings the metadata reply
  // carries, until an Assess has answered - then that reply's list, which
  // holds those rules too, so nothing is counted twice
  let {
    findings = [],
    assessed,
  }: {
    findings?: LevelFinding[]
    assessed?: AssessState
  } = $props()

  const rows = $derived(warnFirst(assessed?.reply?.findings ?? findings))
</script>

<section class="findings" aria-label="Findings">
  <span class="muted">Findings</span>
  {#if rows.length}
    <ul>
      {#each rows as row, i (i)}
        <li>
          <Tag
            size="sm"
            type={row.severity === 'warn' ? 'warm-gray' : 'blue'}
            icon={row.severity === 'warn' ? WarningAlt : undefined}
          >
            {row.severity}
          </Tag>
          <span class="says">{row.says}</span>
          {#if formatAt(row.at)}
            <code class="at">{formatAt(row.at)}</code>
          {/if}
        </li>
      {/each}
    </ul>
  {:else}
    <div class="none">No findings</div>
  {/if}
  {#if assessed?.reply}
    <div class="measured muted">{measuredLine(assessed.reply)}</div>
  {/if}
  {#if assessed && assessed.error != null}
    <ErrorLine error={assessed.error} doing="assess this file" />
  {/if}
</section>

<style>
  ul {
    list-style: none;
    margin: var(--cds-spacing-01) 0 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: var(--cds-spacing-02);
  }
  li {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--cds-spacing-02);
  }
  .says {
    flex: 1 1 20ch;
  }
  .at {
    font-size: var(--cds-label-01-font-size);
  }
  .measured {
    margin-top: var(--cds-spacing-02);
    font-size: var(--cds-label-01-font-size);
    overflow-wrap: anywhere;
  }
</style>
