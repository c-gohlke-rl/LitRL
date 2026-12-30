import React from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { vi } from "vitest";

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }));
vi.mock("axios", () => ({
  default: { create: () => api, isAxiosError: () => true },
}));

vi.mock("../modal/Modal", () => ({
  default: ({ cpuConfig, setCpuConfig }: { cpuConfig: object; setCpuConfig: (cpuConfig: object) => void }) => (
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

const EMPTY_GRID = Array.from({ length: 6 }, () => Array.from({ length: 7 }, () => [0, 0]));

function botPlayCalls(): unknown[][] {
  return api.post.mock.calls.filter(([url]) => String(url).endsWith("/connect_four/bot_play"));
}

function serverWaitsFor(turn: string) {
  api.get.mockImplementation(async (url: string) =>
    url.endsWith("/connect_four/bot_progress")
      ? { data: 0 }
      : { data: { grid: EMPTY_GRID, outcome: null, turn, busy: false } }
  );
}

// A server whose progress stands still, as while it loads a model; the test changes `game` as the game goes on.
function serverWithGame(game: { grid: number[][][]; turn: string; busy: boolean }) {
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

// Lets the page run for a while under fake timers, a step at a time so that its effects start their own timers.
async function advance(ms: number) {
  for (let elapsed = 0; elapsed < ms; elapsed += 50) {
    await act(() => vi.advanceTimersByTimeAsync(50));
  }
}

beforeEach(() => {
  api.get.mockReset();
  api.post.mockReset();
  sessionStorage.clear();
});

afterEach(() => {
  vi.useRealTimers();
});

test("the disks of a board are rendered without a React warning", async () => {
  const errors = vi.spyOn(console, "error");
  const grid = EMPTY_GRID.map((row, rowIndex) => row.map((cell) => (rowIndex === 5 ? [0, 1] : cell)));
  api.get.mockResolvedValue({ data: { grid, outcome: null, turn: "human", busy: false } });

  const { container } = render(<Game />);

  await waitFor(() => expect(container.querySelectorAll("img.disk")).toHaveLength(7));
  expect(errors).not.toHaveBeenCalled();
});

test("the bot's move is requested when the page loads on the bot's turn", async () => {
  serverWaitsFor("bot");
  api.post.mockResolvedValue({
    data: { grid: EMPTY_GRID, outcome: null, turn: "human", action: 3 },
  });

  render(<Game />);

  await waitFor(() => expect(botPlayCalls()).toHaveLength(1));
  expect(botPlayCalls()[0][1]).toEqual({
    agent_type: "expert_iteration",
    rollout_policy: "random",
    simulations: 100,
  });
});

test("the bot's move is not requested on the human's turn", async () => {
  serverWaitsFor("human");

  render(<Game />);

  await waitFor(() => expect(api.get).toHaveBeenCalled());
  await new Promise((r) => setTimeout(r, 50));
  expect(botPlayCalls()).toHaveLength(0);
});

test("a column is a button that plays it", async () => {
  serverWaitsFor("human");
  api.post.mockResolvedValue({ data: { grid: EMPTY_GRID, outcome: null, turn: "human" } });

  render(<Game />);
  await waitFor(() => expect(api.get).toHaveBeenCalled());
  const columns = screen.getAllByRole("button", { name: /^Play column \d$/ });
  expect(columns).toHaveLength(7);
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "Play column 4" })));

  await waitFor(() =>
    expect(api.post).toHaveBeenCalledWith(expect.stringMatching(/\/connect_four\/play$/), "", { params: { action: 3 } })
  );
});

test("a failed bot move can be retried", async () => {
  serverWaitsFor("bot");
  api.post.mockRejectedValueOnce({ response: { status: 500 } });
  api.post.mockResolvedValue({
    data: { grid: EMPTY_GRID, outcome: null, turn: "human", action: 3 },
  });

  const { container } = render(<Game />);
  const retry = await screen.findByText("The bot could not play. Retry");
  expect(container.querySelector<HTMLIonButtonElement>("#restart-game")!.disabled).toBe(false);
  fireEvent.click(retry);

  await waitFor(() => expect(botPlayCalls()).toHaveLength(2));
  await waitFor(() => expect(screen.queryByText("The bot could not play. Retry")).toBeNull());
});

test("the opponent settings survive a reload of the page", async () => {
  serverWaitsFor("human");
  const firstLoad = render(<Game />);
  fireEvent.click(screen.getByText("pick settings"));
  await waitFor(() => expect(screen.getByRole("status").textContent).toContain("3000"));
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
  const BOT_MOVED_GRID = EMPTY_GRID.map((row, rowIndex) => row.map((cell) => (rowIndex === 5 ? [1, 0] : cell)));
  const game = { grid: EMPTY_GRID, turn: "bot", busy: true };
  const counts = serverWithGame(game);
  api.post.mockRejectedValue({ response: { status: 409 } });

  const { container } = render(<Game />);
  await waitFor(() => expect(counts.observed).toBeGreaterThanOrEqual(3), {
    timeout: 3000,
  });
  Object.assign(game, { grid: BOT_MOVED_GRID, turn: "human", busy: false });

  await waitFor(() => expect(container.querySelectorAll("img.disk")).toHaveLength(7), { timeout: 3000 });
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

test("the wait for a busy server ends when the page is left", async () => {
  vi.useFakeTimers();
  const counts = serverWithGame({ grid: EMPTY_GRID, turn: "bot", busy: true });
  api.post.mockRejectedValue({ response: { status: 409 } });

  const { unmount } = render(<Game />);
  await advance(1500);
  expect(counts.observed).toBeGreaterThanOrEqual(3);

  unmount();
  const requests = api.get.mock.calls.length;
  await advance(3000);
  expect(api.get.mock.calls.length).toBe(requests);
});

test("the bot's progress is no longer read when the page is left", async () => {
  vi.useFakeTimers();
  serverWaitsFor("bot");
  api.post.mockReturnValue(new Promise(() => {}));

  const { unmount } = render(<Game />);
  await advance(400);
  expect(api.get.mock.calls.length).toBeGreaterThanOrEqual(3);

  unmount();
  const requests = api.get.mock.calls.length;
  await advance(1000);
  expect(api.get.mock.calls.length).toBe(requests);
});

test("a game that could not be loaded says so and can be loaded again", async () => {
  api.get.mockRejectedValueOnce(new Error("Network Error"));
  const BOARD_GRID = EMPTY_GRID.map((row, rowIndex) => row.map((cell) => (rowIndex === 5 ? [0, 1] : cell)));
  api.get.mockResolvedValue({ data: { grid: BOARD_GRID, outcome: null, turn: "human", busy: false } });

  const { container } = render(<Game />);
  fireEvent.click(await screen.findByText("Could not load the game. Retry"));

  await waitFor(() => expect(container.querySelectorAll("img.disk")).toHaveLength(7));
  expect(screen.queryByText("Could not load the game. Retry")).toBeNull();
  expect(api.get).toHaveBeenCalledTimes(2);
});

test("the game cannot be restarted while the bot thinks", async () => {
  serverWaitsFor("bot");
  let botPlays = (response: object) => {};
  api.post.mockReturnValue(new Promise((resolve) => (botPlays = resolve)));

  const { container } = render(<Game />);
  const restart = container.querySelector<HTMLIonButtonElement>("#restart-game")!;
  expect(restart.disabled).toBeFalsy();
  await waitFor(() => expect(botPlayCalls()).toHaveLength(1));
  expect(restart.disabled).toBe(true);

  await act(async () => botPlays({ data: { grid: EMPTY_GRID, outcome: null, turn: "human", action: 3 } }));
  await waitFor(() => expect(restart.disabled).toBe(false));
});
