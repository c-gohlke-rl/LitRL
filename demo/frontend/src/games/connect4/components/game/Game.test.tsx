import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { vi } from "vitest";

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }));
vi.mock("axios", () => ({
  default: { create: () => api, isAxiosError: () => true },
}));

vi.mock("../modal/Modal", () => ({
  default: ({
    cpuConfig,
    setCpuConfig,
  }: {
    cpuConfig: object;
    setCpuConfig: (cpuConfig: object) => void;
  }) => (
    <>
      <output>{JSON.stringify(cpuConfig)}</output>
      <button
        onClick={() =>
          setCpuConfig({
            agentType: "mcts",
            simulations: 3000,
            rolloutPolicy: "sac",
          })
        }
      >
        pick settings
      </button>
    </>
  ),
}));

import Game from "./Game";

const EMPTY_GRID = Array.from({ length: 6 }, () =>
  Array.from({ length: 7 }, () => [0, 0])
);

function botPlayCalls(): unknown[][] {
  return api.post.mock.calls.filter(([url]) =>
    String(url).endsWith("/connect_four/bot_play")
  );
}

function serverWaitsFor(turn: string) {
  api.get.mockImplementation(async (url: string) =>
    url.endsWith("/connect_four/bot_progress")
      ? { data: 0 }
      : { data: { grid: EMPTY_GRID, outcome: null, turn, busy: false } }
  );
}

// A server whose progress stands still, as while it loads a model; the test changes `game` as the game goes on.
function serverWithGame(game: {
  grid: number[][][];
  turn: string;
  busy: boolean;
}) {
  const counts = { observed: 0 };
  api.get.mockImplementation(async (url: string) => {
    if (url.endsWith("/connect_four/bot_progress")) {
      return { data: 0 };
    }
    counts.observed += 1;
    return { data: { outcome: null, ...game } };
  });
  return counts;
}

beforeEach(() => {
  api.get.mockReset();
  api.post.mockReset();
  sessionStorage.clear();
});

test("the bot's move is requested when the page loads on the bot's turn", async () => {
  serverWaitsFor("bot");
  api.post.mockResolvedValue({
    data: { grid: EMPTY_GRID, outcome: null, turn: "human", action: 3 },
  });

  render(<Game />);

  await waitFor(() => expect(botPlayCalls()).toHaveLength(1));
  expect(botPlayCalls()[0][1]).toEqual({
    agent_type: "mcts",
    rollout_policy: "random",
    simulations: 500,
  });
});

test("the bot's move is not requested on the human's turn", async () => {
  serverWaitsFor("human");

  render(<Game />);

  await waitFor(() => expect(api.get).toHaveBeenCalled());
  await new Promise((r) => setTimeout(r, 50));
  expect(botPlayCalls()).toHaveLength(0);
});

test("a failed bot move can be retried", async () => {
  serverWaitsFor("bot");
  api.post.mockRejectedValueOnce({ response: { status: 500 } });
  api.post.mockResolvedValue({
    data: { grid: EMPTY_GRID, outcome: null, turn: "human", action: 3 },
  });

  render(<Game />);
  fireEvent.click(await screen.findByText("The bot could not play. Retry"));

  await waitFor(() => expect(botPlayCalls()).toHaveLength(2));
  await waitFor(() =>
    expect(screen.queryByText("The bot could not play. Retry")).toBeNull()
  );
});

test("the opponent settings survive a reload of the page", async () => {
  serverWaitsFor("human");
  const firstLoad = render(<Game />);
  fireEvent.click(screen.getByText("pick settings"));
  await waitFor(() =>
    expect(screen.getByRole("status").textContent).toContain("3000")
  );
  firstLoad.unmount();

  serverWaitsFor("bot");
  api.post.mockResolvedValue({
    data: { grid: EMPTY_GRID, outcome: null, turn: "human", action: 3 },
  });
  render(<Game />);

  expect(JSON.parse(screen.getByRole("status").textContent!)).toEqual({
    agentType: "mcts",
    simulations: 3000,
    rolloutPolicy: "sac",
  });
  await waitFor(() => expect(botPlayCalls()).toHaveLength(1));
  expect(botPlayCalls()[0][1]).toEqual({
    agent_type: "mcts",
    rollout_policy: "sac",
    simulations: 3000,
  });
});

test("the bot's move is not asked for again while the server reports the game busy", async () => {
  const game = { grid: EMPTY_GRID, turn: "bot", busy: true };
  const counts = serverWithGame(game);
  api.post.mockRejectedValue({ response: { status: 409 } });

  render(<Game />);

  await waitFor(() => expect(counts.observed).toBeGreaterThanOrEqual(6), {
    timeout: 4000,
  });
  expect(botPlayCalls()).toHaveLength(1);
  expect(screen.queryByText("The bot could not play. Retry")).toBeNull();

  // End the wait, so that it does not run on into the next test.
  Object.assign(game, { turn: "human", busy: false });
  const observed = counts.observed;
  await waitFor(() => expect(counts.observed).toBeGreaterThan(observed), {
    timeout: 3000,
  });
});

test("the board is shown without another request when the earlier request has played the bot's move", async () => {
  const BOT_MOVED_GRID = EMPTY_GRID.map((row, rowIndex) =>
    row.map((cell) => (rowIndex === 5 ? [1, 0] : cell))
  );
  const game = { grid: EMPTY_GRID, turn: "bot", busy: true };
  const counts = serverWithGame(game);
  api.post.mockRejectedValue({ response: { status: 409 } });

  const { container } = render(<Game />);
  await waitFor(() => expect(counts.observed).toBeGreaterThanOrEqual(3), {
    timeout: 3000,
  });
  Object.assign(game, { grid: BOT_MOVED_GRID, turn: "human", busy: false });

  await waitFor(
    () => expect(container.querySelectorAll("img.disk")).toHaveLength(7),
    { timeout: 3000 }
  );
  expect(botPlayCalls()).toHaveLength(1);
  expect(screen.queryByText("The bot could not play. Retry")).toBeNull();
});

test("the bot's move is asked for once more when the earlier request ended without playing it", async () => {
  const game = { grid: EMPTY_GRID, turn: "bot", busy: true };
  const counts = serverWithGame(game);
  api.post.mockRejectedValueOnce({ response: { status: 409 } });
  api.post.mockResolvedValue({
    data: { grid: EMPTY_GRID, outcome: null, turn: "human", action: 3 },
  });

  render(<Game />);
  await waitFor(() => expect(counts.observed).toBeGreaterThanOrEqual(3), {
    timeout: 3000,
  });
  expect(botPlayCalls()).toHaveLength(1);
  game.busy = false;

  await waitFor(() => expect(botPlayCalls()).toHaveLength(2), {
    timeout: 3000,
  });
  await new Promise((r) => setTimeout(r, 700));
  expect(botPlayCalls()).toHaveLength(2);
  expect(screen.queryByText("The bot could not play. Retry")).toBeNull();
});
