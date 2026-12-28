import React from "react";
import { render, screen, waitFor } from "@testing-library/react";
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

test("the video is requested without headers of its own, so that the browser sends no preflight", async () => {
  get.mockResolvedValue({ data: new Blob() });
  URL.createObjectURL = () => "blob:video";
  const { container } = render(<EnvContainer name="Acrobot-v1" />);
  await waitFor(() =>
    expect(container.querySelector("video")?.src).toBe("blob:video")
  );
  expect(get).toHaveBeenCalledWith(
    expect.stringMatching(/\/get_huggingface_video\?env_id=Acrobot-v1$/),
    { responseType: "blob" }
  );
});
