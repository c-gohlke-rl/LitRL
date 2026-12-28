// jest-dom adds custom jest matchers for asserting on DOM nodes.
// allows you to do things like:
// expect(element).toHaveTextContent(/react/i)
// learn more: https://github.com/testing-library/jest-dom
import "@testing-library/jest-dom/extend-expect";

// Mock matchmedia
window.matchMedia =
  window.matchMedia ||
  function () {
    return {
      matches: false,
      addListener: function () {},
      removeListener: function () {},
    };
  };

// Ionic's <ion-app> starts its browser-only helpers (tap handling, status bar, keyboard) from an idle callback.
// jsdom has none, so Ionic falls back to a 32 ms timer, which can fire after a test file's window is gone.
window.requestIdleCallback = () => 0;
