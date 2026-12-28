import React from "react";
import { render } from "@testing-library/react";
import { MemoryRouter, Route } from "react-router-dom";
import { vi } from "vitest";

vi.mock("../components/EnvContainer", () => ({
  default: ({ name }: { name: string }) => <output>video of {name}</output>,
}));
vi.mock("../games/connect4/components/game/Game", () => ({
  default: () => <output>the game</output>,
}));

import Page from "./Page";

function renderPage(
  name: string,
  videoEnvs: string[] | null,
  videoEnvsFailed = false
): HTMLElement {
  return render(
    <MemoryRouter initialEntries={["/folder/" + name]}>
      <Route path="/folder/:name">
        <Page videoEnvs={videoEnvs} videoEnvsFailed={videoEnvsFailed} />
      </Route>
    </MemoryRouter>
  ).container;
}

test("an environment the backend has a video for shows its video", () => {
  const container = renderPage("Acrobot-v1", ["CartPole-v1", "Acrobot-v1"]);
  expect(container.querySelector("output")?.textContent).toBe(
    "video of Acrobot-v1"
  );
});

test("a video page says it is loading until the backend lists its videos", () => {
  const container = renderPage("Acrobot-v1", null);
  expect(container.querySelector("ion-title")?.textContent).toBe("Acrobot-v1");
  expect(container.querySelector("ion-content p")?.textContent).toBe(
    "Loading…"
  );
  expect(container.querySelector("output")).toBeNull();
});

test("the game does not wait for the list of videos", () => {
  const container = renderPage("ConnectFour", null);
  expect(container.querySelector("output")?.textContent).toBe("the game");
});

test("a video page says so when the list of videos could not be loaded", () => {
  const container = renderPage("Acrobot-v1", null, true);
  expect(container.querySelector("ion-content p")?.textContent).toBe(
    "Could not load the list of videos."
  );
});

test("the game does not need the list of videos", () => {
  const container = renderPage("ConnectFour", null, true);
  expect(container.querySelector("output")?.textContent).toBe("the game");
});

test("an unknown page says so under its header", () => {
  const container = renderPage("Nope-v0", ["CartPole-v1"]);
  expect(container.querySelector("ion-title")?.textContent).toBe("Nope-v0");
  expect(container.querySelector("ion-content p")?.textContent).toBe(
    "Page not found."
  );
});
