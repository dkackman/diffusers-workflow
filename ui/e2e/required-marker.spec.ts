import { expect, test } from './test'

// A task argument the server's schema calls required is marked in the form,
// whether the step holds it empty or does not hold it at all (#2177)
test('a required task argument is marked', async ({ page, request }) => {
  const saved = await request.put('/api/workflows/required-marker-probe', {
    data: {
      workflow: {
        id: 'required-marker-probe',
        steps: [
          {
            name: 'process',
            task: { command: 'film_grain', arguments: { media: '' } },
            result: { content_type: 'image/png' },
          },
        ],
      },
    },
  })
  expect(saved.ok()).toBe(true)
  await page.goto('/#/ws/default/edit/required-marker-probe')
  await page.getByRole('button', { name: 'full' }).first().click()
  const marks = page.locator('.args label .req')
  await expect(marks).toHaveCount(1)
  await expect(marks.first()).toBeVisible()

  await page.getByRole('button', { name: 'task step' }).click()
  const added = page.locator('.steprow').last()
  const command = added.getByLabel('command')
  await command.fill('film_grain')
  await command.press('Tab')
  await expect(added.locator('.args label .req')).toHaveCount(1)

  // the unwritten row becomes an ordinary argument once given a value
  const remove = added.getByRole('button', { name: 'remove this argument' })
  await expect(remove).toHaveCount(0)
  const media = added.locator('.args').getByRole('combobox').first()
  await media.fill('asset:a.png')
  await media.press('Tab')
  await expect(remove).toHaveCount(1)
  await request.delete('/api/workflows/required-marker-probe')
})
