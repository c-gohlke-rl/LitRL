import React from "react";
import { render } from "@testing-library/react";
import { vi } from "vitest";

const pending = vi.hoisted(() => () => new Promise(() => {}));
vi.mock("axios", () => ({
  default: { create: () => ({ get: pending, post: pending }) },
}));

import App from "./App";

test("renders without crashing", () => {
  const { baseElement } = render(<App />);
  expect(baseElement).toBeDefined();
});
