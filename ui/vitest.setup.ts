import '@testing-library/jest-dom/vitest'

// jsdom has no Web Animations API; Svelte transitions call element.animate
// and would throw on mount. A stub that finishes at once keeps the DOM
// assertions about what mounted, without animating anything.
if (typeof Element !== 'undefined' && !Element.prototype.animate) {
  Element.prototype.animate = function () {
    const animation = {
      finished: Promise.resolve(),
      cancel() {},
      finish() {},
      onfinish: null as null | (() => void),
      oncancel: null as null | (() => void),
      currentTime: 0,
      playState: 'finished',
    }
    queueMicrotask(() => animation.onfinish?.())
    return animation as unknown as Animation
  }
}

// jsdom has no matchMedia either; `prefersReducedMotion` (svelte/motion)
// reads it at import. Nothing in the suite asserts on motion, so every
// query answers "does not match".
if (typeof window !== 'undefined' && !window.matchMedia) {
  window.matchMedia = (query: string) =>
    ({
      matches: false,
      media: query,
      onchange: null,
      addEventListener() {},
      removeEventListener() {},
      addListener() {},
      removeListener() {},
      dispatchEvent: () => false,
    }) as MediaQueryList
}

// jsdom has no ResizeObserver; the kit's slider watches its thumb's size.
// Nothing is laid out here, so nothing is ever resized.
if (typeof window !== 'undefined' && !window.ResizeObserver) {
  window.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

// jsdom 31.1 added setPointerCapture, but only the mouse's pointer id is ever
// "active" there: a touch or second finger fired at a component throws
// NotFoundError, which no browser does for a pointer that is down. A no-op; a
// test that asserts on capture puts its own spy on the element.
if (typeof Element !== 'undefined') {
  Element.prototype.setPointerCapture = function () {}
}

// jsdom implements neither window.scrollTo nor media playback, and logs
// "Not implemented" to stderr on every call. Both are silent no-ops here (play
// resolves, as a browser's does); a test that asserts on scrolling spies on
// window.scrollTo over this stub.
if (typeof window !== 'undefined') {
  window.scrollTo = () => {}
}
if (typeof HTMLMediaElement !== 'undefined') {
  HTMLMediaElement.prototype.pause = function () {}
  HTMLMediaElement.prototype.play = function () {
    return Promise.resolve()
  }
  HTMLMediaElement.prototype.load = function () {}
}
