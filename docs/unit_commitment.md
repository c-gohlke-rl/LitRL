# Unit commitment

`UnitCommitment-v0` is the unit commitment problem of a power system as a Gymnasium environment: each hour of a day,
decide how much each of three generators (baseload, mid-merit, peaker) produces, to serve the demand at the lowest
cost. The cost counts fuel, start-ups and lost load, and a generator keeps to its output range and to its minimum up
and down times.

Each generator sits at its own bus, and `env.demand` is the demand per hour and bus in MW. A 150 MW line joins the
baseload bus and the mid-merit bus, a 50 MW line the mid-merit bus and the peaker bus (`LINE_CAPACITY`). The lines
carry what a bus produces beyond its demand to the other buses; the load that they cannot bring is lost.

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
