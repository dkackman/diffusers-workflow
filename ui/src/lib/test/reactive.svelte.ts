/** `value` as reactive state, the way a page holds the document it hands an
 * editor. Read a write back from what this returns, not from `value`. */
export function reactive<T extends object>(value: T): T {
  const state = $state(value)
  return state
}
