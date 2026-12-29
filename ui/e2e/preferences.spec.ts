import { expect, test } from './test'

test('the old status link lands on Activity and the sidebar names the Server pages', async ({
  page,
}) => {
  await page.goto('/#/server/status')
  await expect(page.getByRole('heading', { name: 'Activity' })).toBeVisible()
  await expect(page).toHaveURL(/#\/server\/activity/)
  const nav = page.getByRole('navigation', { name: 'navigation' })
  for (const name of ['Activity', 'Models', 'Connect', 'System']) {
    await expect(nav.getByRole('link', { name, exact: true })).toBeVisible()
  }
})

test('the top bar schema link opens the schema', async ({ page }) => {
  await page.goto('/#/server/activity')
  await page.getByRole('button', { name: 'Help' }).click()
  await page.getByRole('menuitem', { name: 'Workflow schema' }).click()
  await expect(page).toHaveURL(/#\/server\/schema/)
  await expect(page.getByRole('heading', { name: 'Schema' })).toBeVisible()
})

test('Models opens on Preferences and answers what runs here', async ({
  page,
}) => {
  await page.goto('/#/server/models')
  const card = page.getByRole('region', { name: 'preference text_to_image' })
  await expect(card).toBeVisible()
  // each tier answers: ready, or a download before its first job, or a refusal
  await expect(
    card
      .getByText(/ready|before its first job|Nothing fits this machine/)
      .first(),
  ).toBeVisible({ timeout: 20_000 })
  // Download now is offered on a tier that downloads first, and only there
  // (#1781); clicking it would fetch real weights, so the smoke only looks
  const tiers = card.locator('.tier')
  for (let n = 0; n < (await tiers.count()); n++) {
    const tier = tiers.nth(n)
    const downloads = await tier.getByText('before its first job').count()
    await expect(
      tier.getByRole('button', { name: 'Download now' }),
    ).toHaveCount(downloads ? 1 : 0)
  }
})

test('editing a ladder re-checks it live and Discard restores it', async ({
  page,
}) => {
  await page.goto('/#/server/models/preferences')
  const card = page.getByRole('region', { name: 'preference text_to_image' })
  await card.getByRole('button', { name: 'Edit', exact: true }).click()

  // the first tier whose ladder starts with two different models: one chip
  // can't be moved, and swapping two of the same name would leave the draft's
  // check looking like the one sent when the editor opened
  const lists = card.getByRole('list', { name: /in the order tried/ })
  const count = await lists.count()
  let at = -1
  for (let n = 0; n < count; n++) {
    const [first, second] = await lists
      .nth(n)
      .locator('li.target code')
      .allTextContents()
    if (second !== undefined && first !== second) {
      at = n
      break
    }
  }
  expect(at, 'a ladder with two different models first').toBeGreaterThanOrEqual(
    0,
  )
  const chain = lists.nth(at)
  const chips = chain.locator('li.target')
  const before = await chips.locator('code').allTextContents()

  const tier = (await chain.getAttribute('aria-label'))!.split(',')[0]!
  const nameOf = (t: unknown) =>
    typeof t === 'string' ? t : (t as { workflow: string }).workflow
  // the dry run of the moved draft, not the check sent when the editor opened
  const checked = page.waitForResponse((response) => {
    if (!/\/api\/preferences\/[^/]+\/check/.test(response.url())) return false
    const body = response.request().postDataJSON() as {
      ladder?: Record<string, unknown[]>
    }
    const names = (body.ladder?.[tier] ?? []).map(nameOf)
    return names[0] === before[1] && names[1] === before[0]
  })

  await chips.first().focus()
  await page.keyboard.press('Alt+ArrowRight')
  await expect(chips.locator('code').first()).not.toHaveText(before[0]!)
  await expect(card.getByText(/Unsaved changes/)).toBeVisible()
  await expect(
    card.getByText(/Jobs already queued keep the model/),
  ).toBeVisible()

  // the dry run answers the edit, and the moved chip shows what that answer
  // says of it
  const response = await checked
  expect(response.ok()).toBe(true)
  const answer = (
    (await response.json()) as {
      tiers: Record<
        string,
        {
          target?: string
          skipped?: { workflow: string }[]
          after?: string[]
        }
      >
    }
  ).tiers[tier]!
  const moved = chips.nth(1)
  await expect(moved.locator('code')).toHaveText(before[0]!)
  if (answer.skipped?.some((s) => s.workflow === before[0])) {
    await expect(moved.locator('s code')).toHaveText(before[0]!)
  } else if (answer.target === before[0]) {
    await expect(moved.getByText('runs here')).toBeVisible()
  } else {
    expect(answer.after ?? []).toContain(before[0])
    await expect(moved.getByText('fallback, not checked here')).toBeVisible()
  }

  await card.getByRole('button', { name: 'Discard' }).click()
  await expect(
    card.getByRole('button', { name: 'Edit', exact: true }),
  ).toBeVisible()
  await card.getByRole('button', { name: 'Edit', exact: true }).click()
  await expect(
    card
      .getByRole('list', { name: /in the order tried/ })
      .nth(at)
      .locator('li.target code'),
  ).toHaveText(before)
})
