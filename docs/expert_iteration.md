# Expert Iteration

A tree search (the expert) plays against itself, and two networks learn from it and guide the next search.
Inspired by AlphaGo; config `expert_iteration_connect_four`.

- **Actor:** learns the share of the search's visits that each move got.
- **Critic:** learns the root value of the search, the mean value of its simulations.

## Rejected experiments

### Critic trained on the game's outcome

AlphaZero trains its value network on the final result of each self-play game. Tried in
[#382](https://github.com/c-gohlke-rl/LitRL/pull/382): one seed, 500 epochs, against the root value under the same
seed and budget.

- **Worse validation:** `val_reward` 0.13 against 0.43 over the last 100 epochs.
- **The critic memorises:** its loss on held-out games is 1.16, above the 1.0 of always predicting a draw, with a
  training loss of 0.66. One game result is too noisy a label for one position.
- **Loses head to head:** -0.45 mean reward over 540 games between the two searches, at 50 to 250 simulations a side.

The root value stays the critic's target.
