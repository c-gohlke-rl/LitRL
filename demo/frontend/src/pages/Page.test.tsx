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

function renderPage(name: string, videoEnvs: string[] | null): HTMLElement {
  return render(
    <MemoryRouter initialEntries={["/folder/" + name]}>
      <Route path="/folder/:name">
        <Page videoEnvs={videoEnvs} />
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

test("a video page stays empty until the backend lists its videos", () => {
  expect(renderPage("Acrobot-v1", null).innerHTML).toBe("");
});

test("the game does not wait for the list of videos", () => {
  const container = renderPage("ConnectFour", null);
  expect(container.querySelector("output")?.textContent).toBe("the game");
});
