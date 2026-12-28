import React from "react";
import { render, screen } from "@testing-library/react";
import { vi } from "vitest";

const pending = vi.hoisted(() => () => new Promise(() => {}));
const get = vi.hoisted(() => vi.fn());
vi.mock("axios", () => ({
  default: { get, create: () => ({ get: pending, post: pending }) },
}));

import App from "./App";

function menuTitles(): (string | null)[] {
  return Array.from(document.querySelectorAll("ion-menu ion-label")).map(
    (label) => label.textContent
  );
}

test("the menu says the videos are loading until the backend lists them", () => {
  get.mockImplementation(pending);
  render(<App />);
  expect(menuTitles()).toEqual(["Loading videos…", "ConnectFour"]);
});

test("the menu lists the environments the backend has a video for", async () => {
  get.mockResolvedValue({ data: ["CartPole-v1", "Acrobot-v1"] });
  render(<App />);
  await screen.findByText("Acrobot-v1");
  expect(get).toHaveBeenCalledWith(
    expect.stringMatching(/\/video_environments$/)
  );
  expect(menuTitles()).toEqual(["CartPole-v1", "Acrobot-v1", "ConnectFour"]);
});

test("the menu says so when the backend cannot list its videos", async () => {
  get.mockRejectedValue(new Error("Network Error"));
  render(<App />);
  await screen.findByText("Could not load the list of videos.");
  expect(menuTitles()).toEqual([
    "ConnectFour",
    "Could not load the list of videos.",
  ]);
});
