<script lang="ts">
  import { Badge } from '../kit/badge'
  import { Button } from '../kit/button'
  import Working from '../ui/Working.svelte'
  import CircleCheck from '@lucide/svelte/icons/circle-check'
  import CircleX from '@lucide/svelte/icons/circle-x'
  import TriangleAlert from '@lucide/svelte/icons/triangle-alert'
  import { untrack } from 'svelte'
  import { action } from '../action.svelte'
  import { api } from '../api'
  import { ApiError } from '../apiErrors'
  import type { Rung } from '../preferences'
  import { resource } from '../resource.svelte'
  import { serverHref } from '../routes'
  import type { PrefetchRequest, PrefetchResult } from '../types'
  import ErrorLine from '../ui/ErrorLine.svelte'
  import {
    downloadNote,
    prefetchSkipLines,
    reasonText,
    refusalLead,
  } from './preferenceCopy'
  import { keepPrefetch, prefetchKey, recallPrefetch } from './prefetchMemory'

  // One tier of a preference's read view: what this machine runs for it, the
  // models passed over and why, and the models after the pick, which are not
  // checked here (#1762). A pick that downloads first offers Download now,
  // which asks the server to fetch what its first job would (#1781). The
  // downloads it started are followed by id, so one that fails or is
  // cancelled is named and the button offered again (#1832). The answer is
  // kept per target, tier and arguments in prefetchMemory, not in this card: the card is rebuilt
  // each time the editor opens and closes, and a rebuilt card that forgot
  // would offer Download now for downloads still running. Downloads that
  // all completed are not the pick made ready: a skipped entry (a checkpoint
  // URL, a gated repo) can keep it downloading first, so the card asks for
  // the preference to be read again and lets that read decide (#1899)
  let {
    tier,
    isDefault,
    rung,
    names,
    targetArguments,
    onrecheck,
  }: {
    tier: string
    isDefault: boolean
    /** This host's answer for the tier; undefined when the read had none */
    rung: Rung | undefined
    /** The tier's targets by name, in ladder order */
    names: readonly string[]
    /** The arguments the ladder gives the picked target, if any */
    targetArguments?: Record<string, unknown>
    /** Read the preference again: `rung` is replaced by each read's */
    onrecheck?: () => void
  } = $props()

  const download = $derived(rung ? downloadNote(rung.notes) : null)
  const fallback = $derived.by(() => {
    if (!rung?.target) return []
    const at = names.indexOf(rung.target)
    return at === -1 ? [] : names.slice(at + 1)
  })

  // The prefetch's answer for the picked target, and its 400. A read that
  // picks another target shows that one's: they are kept per target, with
  // this tier and the arguments the ladder gives it.
  // `kept` moves when this card keeps an answer, so the read below is
  // taken again
  let kept = $state(0)
  let refused = $state<{ target: string; error: unknown } | null>(null)
  const memory = $derived(
    rung?.target ? prefetchKey(rung.target, tier, targetArguments) : null,
  )
  const result = $derived.by((): PrefetchResult | null => {
    void kept
    return memory ? recallPrefetch(memory) : null
  })
  // A pick that no longer downloads first has nothing to follow: forget
  // its answer, so a later delete of the model starts from the button
  $effect(() => {
    if (memory && !rung?.error && !download) keepPrefetch(memory, null)
  })
  // Answered, and nothing was started: every entry was skipped (the lines
  // below say why) or there was nothing left to fetch
  const nothingStarted = $derived(!!result && result.started.length === 0)
  const refusal = $derived(
    refused && refused.target === rung?.target ? refused.error : null,
  )
  const skipLines = $derived(result ? prefetchSkipLines(result.skipped) : [])

  // The downloads list as read for one prefetch answer: a read made for an
  // earlier answer says nothing about this one's ids. Lazy, as there is
  // nothing to ask before a prefetch
  const downloadsRead = resource(
    async () => {
      const answer = result
      if (!answer?.started.length) return null
      const { downloads } = await api.listDownloads()
      return { answer, downloads }
    },
    {
      watch: ['models'],
      lazy: true,
      alsoLive: (): number | null => (running ? 2000 : null),
    },
  )
  // Each started download as last known; undefined for one the server no
  // longer lists (it restarted)
  const followed = $derived.by(() => {
    if (!result) return []
    const read = downloadsRead.data
    if (read?.answer !== result) return result.started
    return result.started.map((s) => read.downloads.find((d) => d.id === s.id))
  })
  const running = $derived(followed.some((d) => d?.status === 'downloading'))
  const failed = $derived(
    running ? undefined : followed.find((d) => d?.status === 'failed'),
  )
  const cancelled = $derived(
    !running && followed.some((d) => d?.status === 'cancelled'),
  )
  // Ended short of the files: failed, cancelled or no longer listed
  const retry = $derived(
    !running && (!!failed || cancelled || followed.some((d) => !d)),
  )
  const completed = $derived(
    !!result?.started.length &&
      followed.every((d) => d?.status === 'completed'),
  )
  // All completed says the files are here, not that the pick is ready: the
  // next preference read says that. It is asked for once per answer, and
  // each read hands this card a new `rung`; one that still downloads first
  // leaves the answer `unfinished`, where the skips say what is missing and
  // the button is offered again
  let recheck: { answer: PrefetchResult; rung: Rung | undefined } | null = null
  let unfinished = $state.raw<PrefetchResult | null>(null)
  $effect(() => {
    if (!completed || !result || unfinished === result) return
    if (recheck?.answer !== result) {
      recheck = { answer: result, rung }
      untrack(() => onrecheck?.())
    } else if (rung !== recheck.rung) unfinished = result
  })
  const checking = $derived(completed && unfinished !== result)
  const downloading = $derived(!!result?.started.length && !retry && !completed)
  // Nothing is in flight and the pick still downloads first: no answer
  // yet, one that ended short, or one whose skips kept anything from starting
  const offer = $derived(
    !result ||
      retry ||
      (completed && !checking) ||
      (nothingStarted && skipLines.length > 0),
  )

  const prefetch = action(
    async (target: string) => {
      refused = null
      try {
        const answer = await api.prefetch({
          workflow_path: target,
          ...(targetArguments && Object.keys(targetArguments).length
            ? { arguments: targetArguments }
            : {}),
          // a ladder's tiers are the server's: draft, standard, best
          tier: tier as PrefetchRequest['tier'],
        })
        keepPrefetch(prefetchKey(target, tier, targetArguments), answer)
        kept++
        return answer
      } catch (e) {
        // A 400 is the workflow refused: shown here, and the button stays
        if (e instanceof ApiError && e.status === 400) {
          refused = { target, error: e }
          return null
        }
        throw e
      }
    },
    { doing: (target) => `download ${target}` },
  )

  const MARK = {
    good: { icon: CircleCheck, ink: 'good' },
    warn: { icon: TriangleAlert, ink: 'warn' },
    bad: { icon: CircleX, ink: 'bad' },
  }
</script>

<div class="tier" data-tier={tier}>
  <h3>
    {tier}{#if isDefault}<Badge variant="running">default</Badge>{/if}
  </h3>
  {#if rung?.error}
    <div class="answer">
      {@render mark('bad')}
      {refusalLead(rung.error, rung.skipped)}
    </div>
  {:else if rung?.target}
    <div class="answer">
      {@render mark(!download ? 'good' : failed ? 'bad' : 'warn')}
      <code>{rung.target}</code>
      {#if download && checking}
        <Working label="checking…" />
      {:else if download && downloading}
        <a class="link" href={serverHref('activity')}>downloading…</a>
      {:else if download}
        <span class="muted">{download.text}</span>
        {#if failed}
          <span class="bad">
            download failed{failed.error ? `: ${failed.error}` : ''}
          </span>
        {:else if cancelled}
          <span class="muted">download cancelled</span>
        {:else if nothingStarted}
          <span class="muted">
            {skipLines.length
              ? 'nothing could be downloaded ahead:'
              : 'nothing was left to download'}
          </span>
        {/if}
        {#if offer}
          <Button
            variant="outline"
            size="sm"
            disabled={prefetch.busy}
            onclick={() => rung.target && prefetch.run(rung.target)}
          >
            Download now
          </Button>
        {/if}
      {:else}
        <span class="muted">ready</span>
      {/if}
    </div>
    {#if download && skipLines.length}
      <ul class="prefetch-skipped">
        {#each skipLines as line, i (i)}
          <li class="muted">
            {#if line.href}
              <a
                class="link"
                href={line.href}
                target="_blank"
                rel="noopener noreferrer"
              >
                {line.text}
              </a>
            {:else}
              {line.text}
            {/if}
          </li>
        {/each}
      </ul>
    {/if}
    {#if refusal}
      <ErrorLine error={refusal} doing="download {rung.target}" />
    {/if}
  {/if}
  {#if rung?.skipped.length}
    <ul class="skipped">
      {#each rung.skipped as skip, i (i + skip.workflow)}
        <li>
          <s>{skip.workflow}</s>
          <span class="muted">{reasonText(skip.reason)}</span>
        </li>
      {/each}
    </ul>
  {/if}
  {#if fallback.length}
    <p class="muted fallback">
      then {fallback.join(', ')} (fallback, not checked here)
    </p>
  {/if}
</div>

{#snippet mark(tone: keyof typeof MARK)}
  {const { icon: Icon, ink } = $derived(MARK[tone])}
  <Icon size={16} class={ink} aria-hidden="true" data-tone={tone} />
{/snippet}

<style>
  .tier {
    font-size: var(--text-sm);
  }
  h3 {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    margin: 0 0 var(--space-2);
  }
  .answer {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
  }
  .skipped,
  .prefetch-skipped,
  .fallback {
    margin: var(--space-2) 0 0;
    padding: 0;
    list-style: none;
  }
  .fallback {
    font-size: inherit;
  }
</style>
