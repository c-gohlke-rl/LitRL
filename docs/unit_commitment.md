# Unit commitment

`UnitCommitment-v0` is the unit commitment problem of a power system as a Gymnasium environment: each hour of a day,
decide how much each of three generators (baseload, mid-merit, peaker) produces, to serve the demand at the lowest
cost. The cost counts fuel, start-ups and lost load, and a generator keeps to its output range and to its minimum up
and down times.

Each generator sits at its own bus. `env.demand` is the demand per hour and bus in MW, and a bus loses the load that
its own generator does not serve.

`MILPAgent` is the reference to compare a learned policy with. It solves the rest of the day as a mixed-integer
linear program with cvxpy and plays its first hour:

```python
from litrl.algo.unit_commitment.agent import MILPAgent
from litrl.env.unit_commitment import UnitCommitment

env = UnitCommitment()
env.reset(seed=0)
agent = MILPAgent()
cost, done = 0.0, False
while not done:
    _, _, done, _, info = env.step(agent.get_action(env))
    cost += info["cost"]
print(f"Cost of the day: ${cost:,.0f}")
```

## Decisions taken

| Decision | Why | PR |
|---|---|---|
| The MILP has one flow variable per direction of each existing line, summed per bus with an incidence matrix. | A variable per pair of buses is 240,000 variables at 100 buses. The 100-bus solve went from 200 s to 124 s at the same cost. | [#386](https://github.com/c-gohlke-rl/LitRL/pull/386) |
| `UnitCommitmentInput.network` is required. The demand, the lost load and the marginal cost are always `(hours, buses)`. | The code had two shapes to handle, with and without a network. | [#402](https://github.com/c-gohlke-rl/LitRL/pull/402) |
| `env.demand` is `(hours, buses)` in MW, with no share of the demand per bus as a constant. | Several buses will have a demand of their own. | [#402](https://github.com/c-gohlke-rl/LitRL/pull/402), [#403](https://github.com/c-gohlke-rl/LitRL/pull/403) |
| The env counts lost load per bus, and `from_env` gives the planner a network without lines. | The env has no lines, so a bus is served by its own generator only. | [#403](https://github.com/c-gohlke-rl/LitRL/pull/403) |
| `reset` divides the day's demand over the buses in proportion to the maximum output of their generators. | Every day can be played without lost load: no bus demands more than 92% of what its generator produces. | [#403](https://github.com/c-gohlke-rl/LitRL/pull/403) |
| The changes to the env and to the planner's input reach main before the speed-up PRs, which sit on top of them. | Each speed-up PR then drops its own check for a missing network. | [#402](https://github.com/c-gohlke-rl/LitRL/pull/402) |
| The graph network that scores the blocks of the merit order is dropped. | Its solver-free plan stays 3–4.5% above the solver and it does not speed the solver up. Its inputs in absolute MW and dollars break when the units change, and its 24-hour output takes no other horizon. | [#390](https://github.com/c-gohlke-rl/LitRL/pull/390), closed |
| The speed-up PRs are proofs of concept and stay drafts, with `[draft - PoC]` in their titles. | Their numbers were measured on synthetic grids, partly with script versions of the code. | |

## Plan

The goal is a plan for a day on a large grid, much faster than the MILP finds it and at almost the same cost. The
PRs go to main in this order (state on 2 January 2027):

| Step | PR | State |
|---|---|---|
| Flow variables only on existing lines | [#386](https://github.com/c-gohlke-rl/LitRL/pull/386) | merged |
| Network required, demand per hour and bus | [#402](https://github.com/c-gohlke-rl/LitRL/pull/402) | merged |
| Demand in MW, lost load per bus, a demand each bus can serve | [#403](https://github.com/c-gohlke-rl/LitRL/pull/403) | open, ready for review |
| Relax and fix: solve the relaxed problem, keep the on/off decisions it puts within 0.01 of 0 or 1, decide the others as a MILP | [#387](https://github.com/c-gohlke-rl/LitRL/pull/387) | draft |
| Random grids and days with their relax-and-fix plans, as a dataset | [#388](https://github.com/c-gohlke-rl/LitRL/pull/388) | draft |
| A plan without a solver, by a merit order of scored blocks | [#389](https://github.com/c-gohlke-rl/LitRL/pull/389) | draft |
| Repair of a plan with the prices of its dispatch: one LP per hour for a fixed on/off plan, then switches chosen by price | [#392](https://github.com/c-gohlke-rl/LitRL/pull/392) | draft |

Once #403 is on main, the four drafts are brought up to date with it.

What the drafts have shown so far, on random grids of the env's three generator types:

- Relax and fix is 10 to 15 times faster than the full MILP, for a plan at most 0.2% more expensive.
- The merit order alone cannot see the lines: 2–3% above the MILP with learned scores, +24% to +48% with fuel costs.
- The price repair, started from a fuel-cost merit order, ends +0.06% to +0.13% above relax and fix and is 14 to 20
  times faster, with no learning.
- On grids where every generator is different, the same repair ends +0.3% to +0.6% above relax and fix, 4 to 7 times
  faster. A learned start plan closes most of that gap in experiment scripts.

## To decide

- **The env has no on/off decision after #403.** Its buses are independent and lost load costs 1000 $/MWh, so the
  best plan runs all three generators for all 24 hours. Lines between the buses would bring the trade-off back.
- **Which grids matter.** On the env's generator types the price repair is enough. On distinct generators the start
  plan decides the result, and the learned start is not in a PR.
- **Ramp limits and reserve.** The model has neither. Ramps tie the hours together, and the price repair relies on
  the hours being independent LPs once the on/off plan is fixed.
- **The learned start.** Moving it into the library means a Lightning module with a YAML config and its schema,
  MLflow and the Hub. The closed #390 is not the design to start from.
- **More days at scale.** The results at 500 and 1,000 buses rest on few days (18 and 8).
