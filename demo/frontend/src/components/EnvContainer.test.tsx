import React from "react";
import { render, screen } from "@testing-library/react";
import { vi } from "vitest";

const get = vi.hoisted(() => vi.fn());
vi.mock("axios", () => ({ default: { get } }));

import EnvContainer from "./EnvContainer";

test("a video that cannot be fetched is replaced by a message", async () => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  get.mockRejectedValue(new Error("Network Error"));
  const { container } = render(<EnvContainer name="Acrobot-v1" />);
  await screen.findByText("Could not load the video of Acrobot-v1.");
  expect(container.querySelector("video")).toBeNull();
});
