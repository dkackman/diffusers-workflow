import { expect, test } from './test'

test('a legacy hash lands under the last-used workspace', async ({ page }) => {
  await page.goto('/#/gallery')
  await expect(page).toHaveURL(/#\/ws\/default\/gallery$/)
  await expect(page.getByRole('heading', { name: 'Gallery' })).toBeVisible()
})

test('the root lands on the overview and the sidebar marks it', async ({
  page,
}) => {
  await page.goto('/')
  await expect(page).toHaveURL(/#\/ws\/default\/overview$/)
  const nav = page.getByRole('navigation', { name: 'navigation' })
  await expect(nav.getByRole('link', { name: 'Overview' })).toHaveAttribute(
    'aria-current',
    'page',
  )
})

test('create a workspace, work in it, delete it', async ({ page }) => {
  await page.goto('/')
  const nav = page.getByRole('navigation', { name: 'navigation' })
  await nav.getByRole('button', { name: 'new workspace' }).click()
  await nav.getByPlaceholder('name').fill('e2e-ws')
  await nav.getByPlaceholder('name').press('Enter')
  await expect(page).toHaveURL(/#\/ws\/e2e-ws\/overview$/)
  // its gallery is scoped: the request carries the workspace
  const galleryRequest = page.waitForRequest(
    (r) =>
      r.url().includes('/api/gallery') && r.url().includes('workspace=e2e-ws'),
  )
  // the previous workspace's sections slide shut while the new one's open,
  // so for a moment both are listed: click the new workspace's own
  await nav.locator('a[href="#/ws/e2e-ws/gallery"]').click()
  await galleryRequest
  // back to default through the sidebar, and the scope follows
  const defaultRequest = page.waitForRequest(
    (r) => r.url().includes('/api/gallery') && !r.url().includes('workspace='),
  )
  await nav.getByRole('link', { name: /^default/ }).click()
  await nav.locator('a[href="#/ws/default/gallery"]').click()
  await defaultRequest
  // delete from its overview
  await page.goto('/#/ws/e2e-ws/overview')
  await page.getByRole('button', { name: 'Delete workspace' }).click()
  const confirm = page.getByRole('alertdialog')
  await expect(confirm).toContainText('Delete workspace "e2e-ws"?')
  await expect(confirm).toContainText('The prompt library and the shared')
  await confirm.getByRole('button', { name: 'Delete workspace' }).click()
  await expect(page).toHaveURL(/#\/ws\/default\/overview$/)
  await expect(nav.getByText('e2e-ws')).toHaveCount(0)
})

test('switching workspace from the gallery lands on the other gallery', async ({
  page,
}) => {
  const name = `e2e-switch-${Date.now().toString(36)}`
  const nav = page.getByRole('navigation', { name: 'navigation' })
  await page.goto('/')
  try {
    await nav.getByRole('button', { name: 'new workspace' }).click()
    await nav.getByPlaceholder('name').fill(name)
    await nav.getByRole('button', { name: 'Create' }).click()
    await expect(page).toHaveURL(new RegExp(`#/ws/${name}/overview$`))
    await page.goto('/#/ws/default/gallery')
    await expect(page.getByRole('heading', { name: 'Gallery' })).toBeVisible()
    // the other workspace's gallery is asked for, scoped to it
    const scoped = page.waitForRequest(
      (r) =>
        r.url().includes('/api/gallery') &&
        r.url().includes(`workspace=${name}`),
    )
    await nav.getByRole('link', { name: new RegExp(`^${name}`) }).click()
    await expect(page).toHaveURL(new RegExp(`#/ws/${name}/gallery$`))
    await scoped
    await expect(page.getByRole('heading', { name: 'Gallery' })).toBeVisible()
  } finally {
    await page.request.delete(
      `/api/workspaces/${encodeURIComponent(name)}?acknowledged=true`,
    )
  }
})

test('an unknown workspace falls back to default and says so', async ({
  page,
}) => {
  await page.goto('/#/ws/nope/gallery')
  await expect(page).toHaveURL(/#\/ws\/default\/overview$/)
  await expect(page.getByText(/No workspace named nope/)).toBeVisible()
})

test('shared prompts and server models are reachable from the sidebar', async ({
  page,
}) => {
  await page.goto('/')
  const nav = page.getByRole('navigation', { name: 'navigation' })
  await nav.getByRole('link', { name: 'Prompts' }).click()
  await expect(page).toHaveURL(/#\/shared\/prompts$/)
  await nav.getByRole('link', { name: 'Models' }).click()
  await expect(page).toHaveURL(/#\/server\/models$/)
})

// #1694: a row's other text once left its name no width at all
test('a sidebar row shows its whole name beside its size', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 720 })
  const name = `gilded-${Date.now().toString(36).slice(-5)}`
  const created = await page.request.post('/api/workspaces', {
    data: { name },
  })
  expect(created.ok()).toBe(true)
  try {
    await page.goto('/')
    const nav = page.getByRole('navigation', { name: 'navigation' })
    const row = nav.locator(`a[title="${name}"]`)
    await expect(row.locator('.size')).toBeVisible()
    const label = row.locator('[data-name]')
    await expect(label).toHaveText(name)
    // neither squeezed away nor elided
    expect(
      await label.evaluate(
        (el) => el.clientWidth > 0 && el.scrollWidth <= el.clientWidth,
      ),
    ).toBe(true)
    // and nothing in the row runs past the sidebar's edge
    const edge = (await nav.boundingBox())!
    const size = (await row.locator('.size').boundingBox())!
    expect(size.x + size.width).toBeLessThanOrEqual(edge.x + edge.width)
  } finally {
    await page.request.delete(
      `/api/workspaces/${encodeURIComponent(name)}?acknowledged=true`,
    )
  }
})

// #1732: rows under a group header once all read as its shared prefix
test('rows inside a group show what tells them apart', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 720 })
  const prefix = `g${Date.now().toString(36).slice(-5)}`
  const suffixes = ['complete', 'smoke-lem-1', 'smoke-lem-2']
  const names = suffixes.map((s) => `${prefix}-${s}`)
  try {
    for (const name of names) {
      const created = await page.request.post('/api/workspaces', {
        data: { name },
      })
      expect(created.ok()).toBe(true)
    }
    await page.goto('/')
    const nav = page.getByRole('navigation', { name: 'navigation' })
    await nav.getByRole('button', { name: new RegExp(`^${prefix}-`) }).click()
    for (const name of names) {
      const label = nav.locator(`a[title="${name}"] [data-name]`)
      await expect(label).toHaveText(name)
      // the prefix takes no width, and the rest is not elided
      expect((await label.locator('.sr-only').boundingBox())!.width).toBe(1)
      expect(
        await label.evaluate((el) => {
          const range = document.createRange()
          range.selectNodeContents(el.lastChild!)
          return (
            range.getBoundingClientRect().right <=
            el.getBoundingClientRect().right + 0.5
          )
        }),
      ).toBe(true)
    }
  } finally {
    for (const name of names)
      await page.request.delete(
        `/api/workspaces/${encodeURIComponent(name)}?acknowledged=true`,
      )
  }
})

// #2143: the group header wore the filled button's ink background under its
// muted text, about 2:1
test('a group header row is readable in both themes', async ({ page }) => {
  const prefix = `c${Date.now().toString(36).slice(-5)}`
  const names = ['a', 'b', 'c'].map((s) => `${prefix}-${s}`)
  try {
    for (const name of names) {
      const created = await page.request.post('/api/workspaces', {
        data: { name },
      })
      expect(created.ok()).toBe(true)
    }
    for (const colorScheme of ['light', 'dark'] as const) {
      await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' })
      await page.goto('/')
      const nav = page.getByRole('navigation', { name: 'navigation' })
      const row = nav.getByRole('button', { name: new RegExp(`^${prefix}-`) })
      for (const hover of [false, true]) {
        if (hover) await row.hover()
        else await page.mouse.move(600, 600)
        // polled: the row's colours ease over 150ms
        await expect
          .poll(() =>
            row.evaluate((el) => {
              // painted, for a token may be in any colour space
              const ctx = document.createElement('canvas').getContext('2d')!
              const luminance = (css: string) => {
                ctx.fillStyle = css
                ctx.fillRect(0, 0, 1, 1)
                const [r, g, b] = [...ctx.getImageData(0, 0, 1, 1).data]
                  .slice(0, 3)
                  .map((v) => {
                    const c = v / 255
                    return c <= 0.04045
                      ? c / 12.92
                      : ((c + 0.055) / 1.055) ** 2.4
                  })
                return 0.2126 * r + 0.7152 * g + 0.0722 * b
              }
              // the first ancestor that paints: the row itself is clear at rest
              let under: Element = el
              while (
                getComputedStyle(under).backgroundColor === 'rgba(0, 0, 0, 0)'
              )
                under = under.parentElement!
              const style = getComputedStyle(el)
              const [lo, hi] = [
                luminance(style.color),
                luminance(getComputedStyle(under).backgroundColor),
              ].sort((x, y) => x - y)
              return style.filter === 'none' ? (hi + 0.05) / (lo + 0.05) : 0
            }),
          )
          .toBeGreaterThanOrEqual(4.5)
      }
    }
  } finally {
    for (const name of names)
      await page.request.delete(
        `/api/workspaces/${encodeURIComponent(name)}?acknowledged=true`,
      )
  }
})

test('workspaces drag into a folder and out, and the server keeps it', async ({
  page,
  request,
}) => {
  const names = ['e2edrag', 'e2edrop', 'e2ethird']
  for (const name of names)
    await request.post('/api/workspaces', { data: { name } })
  await page.goto('/')
  const nav = page.getByRole('navigation', { name: 'navigation' })
  const row = (name: string) => nav.getByTitle(name, { exact: true })
  try {
    await row('e2edrag').dragTo(row('e2edrop'))
    const field = nav.getByLabel('folder name')
    await expect(field).toBeFocused()
    await field.fill('E2E films')
    await field.press('Enter')
    const folder = nav.getByRole('button', { name: /^E2E films/ })
    await expect(folder).toContainText('2')
    await row('e2ethird').dragTo(folder)
    await expect(folder).toContainText('3')
    // another browser would see it too: a reload reads it from the server
    await page.reload()
    await expect(folder).toContainText('3')

    // the default workspace takes nothing and goes nowhere
    await row('default').first().dragTo(folder)
    await expect(folder).toContainText('3')

    // out again: the zone shows only while something in a folder is dragged
    await row('e2ethird').hover()
    await page.mouse.down()
    await page.mouse.move(100, 300, { steps: 5 })
    const zone = nav.getByText('Move out of E2E films')
    await zone.hover()
    await zone.hover()
    await page.mouse.up()
    await expect(folder).toContainText('2')
    // a drag is not a click: still on the default workspace
    await expect(page).toHaveURL(/#\/ws\/default\/overview$/)
  } finally {
    for (const name of names)
      await request.delete(`/api/workspaces/${name}?acknowledged=true`)
  }
})
