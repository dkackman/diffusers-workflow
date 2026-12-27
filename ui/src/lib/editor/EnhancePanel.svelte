<script lang="ts">
  import {
    Button,
    FormHelperText,
    InlineLoading,
    Link,
    Select,
    SelectItem,
    Tag,
    TextArea,
    Tile,
  } from 'carbon-components-svelte'
  import CheckmarkOutline from 'carbon-icons-svelte/lib/CheckmarkOutline.svelte'
  import Download from 'carbon-icons-svelte/lib/Download.svelte'
  import MagicWand from 'carbon-icons-svelte/lib/MagicWand.svelte'
  import Details from '../ui/Details.svelte'
  import Suggest from '../ui/Suggest.svelte'
  import type { Enhancer } from '../enhancer.svelte'
  import { jobHref } from '../routes'

  // The prompt editor's "Enhance with AI" panel. Its state is the page's
  // Enhancer, so a view switch that unmounts this keeps a download going
  let { enhancer, onuse }: { enhancer: Enhancer; onuse: () => void } = $props()
</script>

<Tile>
  <h2><MagicWand /> Enhance with AI</h2>
  <FormHelperText>
    Expand an idea into a full prompt with a local language model. Runs as an
    ordinary job - it waits its turn behind anything generating.
  </FormHelperText>
  {#if enhancer.down}
    <FormHelperText>
      Enhancement is unavailable - the server reported no enhancer presets.
      Editing and saving still work.
    </FormHelperText>
  {/if}
  <div class="fields">
    <Select
      labelText="preset"
      id="enhance-preset"
      selected={enhancer.presetKey}
      onchange={(e) => enhancer.pickPreset(e.currentTarget.value)}
    >
      {#each enhancer.presets as p (p.key)}
        <SelectItem value={p.key} text={p.label} />
      {/each}
    </Select>
    <div class="modelrow">
      <Suggest
        labelText="model"
        id="enhance-model"
        suggestions={enhancer.preset?.models ?? []}
        bind:value={enhancer.model}
        placeholder="Hugging Face repo id"
      />
      {#if enhancer.model}
        {#if enhancer.modelCached}
          <span title="already in the local model cache">
            <Tag size="sm" type="green">cached</Tag>
          </span>
        {:else if enhancer.downloading}
          <span title="downloading to the local model cache">
            <InlineLoading size="sm" description="downloading…" />
          </span>
        {:else}
          <Button
            kind="tertiary"
            size="field"
            icon={Download}
            onclick={() => enhancer.downloadModel()}
            title="download this model to the local cache now - otherwise the first enhancement downloads it"
          >
            Download
          </Button>
        {/if}
      {/if}
    </div>
    <Select
      labelText="device"
      id="enhance-device"
      bind:selected={enhancer.device}
      title="where the language model runs - cpu keeps VRAM free for generation"
    >
      <SelectItem value="" text="preset default (cpu)" />
      <SelectItem value="cuda" text="cuda" />
      <SelectItem value="mps" text="mps" />
      <SelectItem value="cpu" text="cpu" />
    </Select>
    <TextArea
      labelText="idea"
      id="enhance-idea"
      rows={3}
      spellcheck="true"
      bind:value={enhancer.idea}
      placeholder={enhancer.preset?.placeholder ?? 'describe what to generate'}
    />
  </div>
  <div class="enhanceactions">
    <Button
      kind="tertiary"
      size="small"
      icon={MagicWand}
      onclick={() => enhancer.generate()}
      disabled={enhancer.busy || !enhancer.presets.length}
      title="expand the idea with the selected model"
    >
      Generate
    </Button>
    {#if enhancer.busy && enhancer.jobId}
      <Button kind="tertiary" size="small" onclick={() => enhancer.cancel()}>
        Cancel
      </Button>
      <Link href={jobHref(enhancer.jobId, enhancer.jobWorkspace)}>
        watch job
      </Link>
    {/if}
    {#if enhancer.status}
      <InlineLoading size="sm" description={enhancer.status} />
    {/if}
  </div>
  {#if enhancer.error}
    <div class="error" role="alert">
      <p>{enhancer.error}</p>
      <Details summary="Engine detail" detail={enhancer.errorDetail} />
    </div>
  {/if}
  {#if enhancer.result}
    <TextArea labelText="result" rows={8} readonly value={enhancer.result} />
    <div class="enhanceactions">
      <Button
        kind="tertiary"
        size="small"
        icon={CheckmarkOutline}
        onclick={onuse}
      >
        Use this prompt
      </Button>
      <Button kind="ghost" size="small" onclick={() => (enhancer.result = '')}>
        Discard
      </Button>
    </div>
  {/if}
</Tile>

<style>
  h2 {
    display: flex;
    align-items: center;
    gap: var(--cds-spacing-03);
  }
  .fields {
    display: grid;
    gap: var(--cds-spacing-05);
    margin-top: var(--cds-spacing-05);
  }
  .modelrow {
    display: flex;
    flex-wrap: wrap;
    align-items: end;
    gap: var(--cds-spacing-03);
  }
  .modelrow > :global(:first-child) {
    flex: 1 1 10rem;
  }
  .enhanceactions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--cds-spacing-03);
    margin: var(--cds-spacing-05) 0;
  }
  .error p {
    margin: 0;
  }
</style>
