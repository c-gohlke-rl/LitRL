# LitRL

<table>
    <tr>
        <td>Compatibility</td>
        <td>
            <a href="https://pypi.org/project/litrl/" target="_blank">
                <img src="https://img.shields.io/pypi/pyversions/litrl.svg?color=%2334D058" alt="Python">
            </a>
            <a href="https://pypi.org/project/litrl/" target="_blank">
                <img src="https://img.shields.io/pypi/v/litrl.svg?color=%2334D058" alt="Pypi">
            </a>
        </td>
    </tr>
    <tr>
        <td>CI</td>
        <td>
            <a href="https://github.com/c-gohlke-rl/LitRL/actions/workflows/pytest.yaml" target="_blank">
                <img
                src="https://github.com/c-gohlke-rl/LitRL/actions/workflows/pytest.yaml/badge.svg?branch=main"
                alt="pytest">
            </a>
            <a href="https://github.com/c-gohlke-rl/LitRL/actions/workflows/lint.yaml" target="_blank">
                <img
                src="https://github.com/c-gohlke-rl/LitRL/actions/workflows/lint.yaml/badge.svg?branch=main"
                alt="Lint">
            </a>
            <a href="https://codecov.io/gh/c-gohlke-rl/LitRL" target="_blank">
                <img
                src="https://codecov.io/gh/c-gohlke-rl/LitRL/graph/badge.svg"
                alt="coverage">
            </a>
        </td>
    </tr>
    <tr>
        <td>Contributing</td>
        <td>
            <a href="https://pypi.org/project/litrl/" target="_blank">
                <img
                src="https://img.shields.io/pypi/l/litrl?color=%2334D058"
                alt="License">
            </a>
        </td>
    </tr>
    <tr>
        <td>Try it out</td>
        <td>
            <a href="https://huggingface.co/c-gohlke/LitRL" target="_blank">
                <img
                src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-Huggingface-F8D521"
                alt="Models">
            </a>
            <a href="https://c-gohlke-litrl-demo-frontend.hf.space/folder/ConnectFour" target="_blank">
                <img
                src="https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Huggingface-F8D521"
                alt="Demo">
            </a>
            <a
            href="https://githubtocolab.com/c-gohlke-rl/LitRL/blob/main/notebooks/colab/train_lunar_sac.ipynb"
            target="_blank">
                <img
                src="https://colab.research.google.com/assets/colab-badge.svg"
                alt="Colab">
            </a>
        </td>
    </tr>
</table>

LitRL is optimized for code readability and expandability. It also provides a structure for Reinforcement Learning research.

It is written by [Clement Gohlke](https://c-gohlke.github.io/), who works on machine learning and mathematical
optimization for the energy industry.

## Get Started

LitRL requires Python 3.13.

```bash
uv pip install LitRL
```

## Run demo locally

```bash
uv run --extra demo python demo/backend/run.py
```

In a separate terminal

```bash
npm install --prefix demo/frontend
npm run dev --prefix demo/frontend
```

## Train

```bash
uv run -m litrl --config=sac_cartpole trainer.limit_train_batches=500
```

## Unit commitment

`UnitCommitment-v0` is the unit commitment problem of a power system as a Gymnasium environment: each hour of a day,
decide how much each of three generators (baseload, mid-merit, peaker) produces, to serve the demand at the lowest
cost. The cost counts fuel, start-ups and lost load, and a generator keeps to its output range and to its minimum up
and down times.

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

## Acknowledgments

The code structure was influenced by implementations in:

- [CleanRL](https://github.com/vwxyzjn/cleanrl/tree/master)
- [Lizhi-sjtu](https://github.com/Lizhi-sjtu/DRL-code-pytorch)
- [lightning_bolts](https://github.com/Lightning-Universe/lightning-bolts/tree/master/src/pl_bolts/models/rl)

Specific algorithms were also influenced by:

- SAC: [Haarnoja SAC](https://github.com/haarnoja/sac)
- Expert Iteration: [MuZero General](https://github.com/werner-duvaud/muzero-general)
