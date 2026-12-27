<script lang="ts">
  import { Badge } from '../kit/badge'
  import { Button } from '../kit/button'
  import AreaField from '../ui/AreaField.svelte'
  import Box from '../ui/Box.svelte'
  import SelectField from '../ui/SelectField.svelte'
  import Working from '../ui/Working.svelte'
  import CircleCheck from '@lucide/svelte/icons/circle-check'
  import Download from '@lucide/svelte/icons/download'
  import Sparkles from '@lucide/svelte/icons/sparkles'
  import Details from '../ui/Details.svelte'
  import Suggest from '../ui/Suggest.svelte'
  import type { Enhancer } from '../enhancer.svelte'
  import { jobHref } from '../routes'

  // The prompt editor's "Enhance with AI" panel. Its state is the page's
  // Enhancer, so a view switch that unmounts this keeps a download going
  let { enhancer, onuse }: { enhancer: Enhancer; onuse: () => void } = $props()
</script>

<Box>
  <h2><Sparkles /> Enhance with AI</h2>
  <p class="hint">
    Expand an idea into a full prompt with a local language model. Runs as an
    ordinary job - it waits its turn behind anything generating.
  </p>
  {#if enhancer.down}
    <p class="hint">
      Enhancement is unavailable - the server reported no enhancer presets.
      Editing and saving still work.
    </p>
  {/if}
  <div class="fields">
    <SelectField
      label="preset"
      id="enhance-preset"
      value={enhancer.presetKey}
      onchange={(e) => enhancer.pickPreset(e.currentTarget.value)}
    >
      {#each enhancer.presets as p (p.key)}
        <option value={p.key}>{p.label}</option>
      {/each}
    </SelectField>
    <div class="modelrow">
      <Suggest
        label="model"
        id="enhance-model"
        suggestions={enhancer.preset?.models ?? []}
        bind:value={enhancer.model}
        placeholder="Hugging Face repo id"
      />
      {#if enhancer.model}
        {#if enhancer.modelCached}
          <span title="already in the local model cache">
            <Badge variant="success">cached</Badge>
          </span>
        {:else if enhancer.downloading}
          <span title="downloading to the local model cache">
            <Working label="downloading…" />
          </span>
        {:else}
          <Button
            variant="outline"
            onclick={() => enhancer.downloadModel()}
            title="download this model to the local cache now - otherwise the first enhancement downloads it"
          >
            <Download />
            Download
          </Button>
        {/if}
      {/if}
    </div>
    <SelectField
      label="device"
      id="enhance-device"
      bind:value={enhancer.device}
      title="where the language model runs - cpu keeps VRAM free for generation"
    >
      <option value="">preset default (cpu)</option>
      <option value="cuda">cuda</option>
      <option value="mps">mps</option>
      <option value="cpu">cpu</option>
    </SelectField>
    <AreaField
      label="idea"
      id="enhance-idea"
      rows={3}
      spellcheck="true"
      bind:value={enhancer.idea}
      placeholder={enhancer.preset?.placeholder ?? 'describe what to generate'}
    />
  </div>
  <div class="enhanceactions">
    <Button
      variant="outline"
      size="sm"
      onclick={() => enhancer.generate()}
      disabled={enhancer.busy || !enhancer.presets.length}
      title="expand the idea with the selected model"
    >
      <Sparkles />
      Generate
    </Button>
    {#if enhancer.busy && enhancer.jobId}
      <Button variant="outline" size="sm" onclick={() => enhancer.cancel()}>
        Cancel
      </Button>
      <a class="link" href={jobHref(enhancer.jobId, enhancer.jobWorkspace)}>
        watch job
      </a>
    {/if}
    {#if enhancer.status}
      <Working label={enhancer.status} />
    {/if}
  </div>
  {#if enhancer.error}
    <div class="error" role="alert">
      <p>{enhancer.error}</p>
      <Details summary="Engine detail" detail={enhancer.errorDetail} />
    </div>
  {/if}
  {#if enhancer.result}
    <AreaField label="result" rows={8} readonly value={enhancer.result} />
    <div class="enhanceactions">
      <Button variant="outline" size="sm" onclick={onuse}>
        <CircleCheck />
        Use this prompt
      </Button>
      <Button variant="ghost" size="sm" onclick={() => (enhancer.result = '')}>
        Discard
      </Button>
    </div>
  {/if}
</Box>

<style>
  h2 {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
  .fields {
    display: grid;
    gap: var(--space-4);
    margin-top: var(--space-4);
  }
  .modelrow {
    display: flex;
    flex-wrap: wrap;
    align-items: end;
    gap: var(--space-2);
  }
  .modelrow > :global(:first-child) {
    flex: 1 1 10rem;
  }
  .enhanceactions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
    margin: var(--space-4) 0;
  }
  .error p {
    margin: 0;
  }
</style>
