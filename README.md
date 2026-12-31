# Physics tower

A transformer that forecasts the sensors of a machine from their past and from the commands planned for it. It has 30 million parameters at the default size, and each machine can bring its own list of sensors and commands.

This repository holds the model, the pretraining script, a small [gate](#the-gate) behind the model, and the tests. It holds no trained weights and no training data.

| | |
|---|---|
| Input | The last 256 steps of the named signals, and the planned values of the commands |
| Output | Nine quantiles, from 10% to 90%, for every sensor at each of the next 96 steps |
| Use | Forecasting and what-if questions on a command. The forecast error can also serve as a fault signal. That scoring code is not included. |
| Status | Research code |

## Install and test

```bash
git clone https://github.com/celesnity/physics-tower
cd physics-tower
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q
```

The tests and the small run below work without a GPU. A few slow tests compile the model; they run only with `PT_TRAIN_TESTS=1`. Two toy-learning tests are known failures and are marked `xfail`; together they take about eight minutes on four CPU cores.

## Train on a toy machine

```bash
python examples/make_tiny_logs.py data/tiny
python -m physics_tower.train --source data/tiny@1 --out runs/tiny \
  --device cpu --steps 20 --warmup 5 --batch-size 8 \
  --width 64 --heads 4 --blocks 4 --predictor-blocks 2 \
  --lr 2.5e-4 --jepa-weight 1.0 --reference-scale-share 0.5 \
  --channel-mask-share 0.25 --eval-every 10 --eval-batches 2
```

The run folder then holds `weights.pt` and `lpm.json`.

Two options of the trainer matter for a real run:

- `--machines 4` draws the windows of one step from four sources instead of one. The batch size must be a multiple of it. The default is 1.
- `--reference-scale-share` scales a share of the windows by a longer reference, the mean and spread of the episode. This reference stops where the forecast begins, because no model in use knows the later steps. Earlier versions of this code read the whole episode, and `--no-reference-until-forecast` brings that back.

We measured both on short runs of 12,000 steps, each against the same run without the change. The data of these runs is not part of this release. The table gives the change in forecast error, so a minus is better.

| Change | Seven daily public sets | Five final public sets | Ten machines never seen in training | Seeds |
|---|---|---|---|---|
| Four machines in a step | -9.6% | -5.8% (-3.6% without MetroPT-3) | -2.2% | 1 |
| Reference from the past only | -3.4% | +1.05% | about level | 2 |

One or two seeds are little evidence, and the two changes were not tested together. The past-only reference is the default because it is correct, not because of its score.

A step whose gradient is not finite is left out. The training log counts these steps as `steps_left_out`. After 100 such steps in a row the run stops with an error and writes no `weights.pt`. Each evaluation line also gives, under `gradient`, the spread of the gradient lengths since the last evaluation and the number of steps left out in that time (`left_out`).

### Go on after a stop

At every evaluation (`--eval-every`, 2,000 steps by default) the trainer writes `checkpoint.pt` to the run folder, in place of the one before. If the run is stopped, give the same command again with `--resume`. Steps after the last checkpoint are done again.

- A resumed run ends with exactly the weights of a run that never stopped. We checked this on the CPU and on one GPU (Tesla T4, default size, 300 steps). Other GPUs may differ slightly.
- All options must stay the same but `--out` and those that only change how fast it runs (`--workers`, `--pack`, `--room`, `--log-every`, `--watch`, `--watch-every`, `--keep-epochs`), and so must the data and the kind of device. Otherwise the trainer says what differs and stops.
- Without `--resume`, the trainer does not start in a folder that holds an unfinished run.
- The checkpoint also holds the state of the optimizer, so it is about three times as large as `weights.pt`. It stays after the run and can then be deleted.

## Long training

A long run counts passes over the data instead of steps. Its windows draw their past at random, from 256 steps up to `--context` (`--any-past --least-history 256`), and windows of narrow machines are packed side by side (`--pack`, the default). This mode goes without `--jepa-weight`, `--refs`, `--split`, `--fitted` and a few more; the trainer says which. The options:

- `--epochs E` shows every row of the data about `E` times and sets `--steps` and the weights of the sources from it. `--most-passes` (default 50) caps a small source with a high weight, and `--least-passes` (default 1) lifts a source that would hardly be seen.
- `--accumulate A` makes one step of `A` times `--batch-size` windows. `--token-budget N` cuts such a step into pieces of at most `N` tokens. The gradient is still that of the whole step.
- `--ema 0.999` keeps an average of the weights and saves it beside them as `weights-average.pt`.
- `--keep-epochs 5` keeps the weights, the average and a checkpoint every five epochs, each in a folder of its own (`epoch-5`, `epoch-10`, ...).
- `--far-limit K` leaves out of the loss the values further than `K` spreads from their past, so a few broken values do not steer the run. With `--log-every` the log gives the share left out (`far_share`).
- `--save-every S` also writes `checkpoint.pt` every `S` steps, between evaluations. It holds the average and the draws too, so `--resume` goes on from the last one.
- `--branch-from PATH --branch-steps S` starts a short run from a `checkpoint.pt` of another run with `--epochs`, or from the folder that holds one (the run folder or an `epoch-*` folder). It takes the weights, and the average, optimiser and draws where the checkpoint has them, with a learning rate of its own.
- `--log-every S` writes a line to `log.jsonl` every `S` steps. `--watch K` scores `K` sources on recordings that are learnt and on others every `--watch-every` steps, to see whether the model learns its data by heart.
- `--workers 3` (the default on Linux) draws the batches in three processes, with the same windows as one process would draw. Elsewhere the default is 0, because the processes are started by fork.

```bash
python -m physics_tower.train --source data/tiny@1 --out runs/tiny-long \
  --device cpu --any-past --context 512 --least-history 256 \
  --epochs 2 --accumulate 2 --ema 0.99 --keep-epochs 1 --far-limit 20 \
  --warmup 5 --batch-size 8 --width 64 --heads 4 --blocks 4 \
  --eval-every 10 --eval-batches 2 --log-every 5
```

The trainer has more options that change the model or the windows, each described in its `--help` line and in the docstring of `train.py`. Among them: a longer and varying past (`--any-past`, `--coarse`), a short path from the commands to the sensors (`--response`), the last steps fed straight to the first forecast steps (`--near`), a fitted linear forecast as an input (`--fitted`), other views of a recording (`--augment`), a memory of other recordings of the same machine (`--refs`), and `--optimizer muon`, which needs a PyTorch that has `torch.optim.Muon`.

## Forecast

```python
from physics_tower.forecast import LpmForecaster

model = LpmForecaster.load("runs/tiny", device="cpu")
window = {
    "step_seconds": 10,
    "horizon": 96,
    "series": [
        {"name": "Pressure", "role": "target", "values": [7.0] * 256},
        {"name": "Motor_current", "role": "observed", "values": [2.0] * 256},
        {
            "name": "Compressor_on",
            "role": "control",
            "values": [0.0] * 256,
            "future": [1.0] * 96,
        },
    ],
}
q10, q50, q90 = model.many([window])[0].T
```

`many` returns three quantiles of the series with the role `target`. `Lpm.forward` in `model.py` gives all nine for every series. The windows of one call need the same series count, history, horizon and step length.

To ask a what-if question, change the `future` of a command and forecast again.

## Use your own logs

A source is a folder with `train.npz`, `val.npz` and `manifest.json`. [`logs.py`](physics_tower/logs.py) describes the fields and checks them. [`make_tiny_logs.py`](examples/make_tiny_logs.py) writes a complete example. Episodes need at least 352 steps at the default sizes, and gaps are NaN. The trainer reads the first 16 signals, sensors before commands, and drops the rest without a message. Raise `--max-series` for a larger machine. Train on healthy operation only if you plan to detect faults from the forecast error.

### A real machine: MetroPT2

[MetroPT2](https://zenodo.org/records/7766691) is a public recording of a train compressor, three months at about one row per second (CC BY 4.0). Download `MetroPT2.csv` (1.2 GB) and convert it:

```bash
mkdir -p data/metropt2
curl -L -o data/metropt2/MetroPT2.csv \
  "https://zenodo.org/api/records/7766691/files/MetroPT2.csv/content"
python examples/convert_metropt2.py data/metropt2/MetroPT2.csv data/metropt2
```

This writes 753 episodes for training and 147 for validation, each of two hours in steps of 10 seconds, with four sensors and one command. Then train with `--source data/metropt2@1`.

- Both reported failures are left out, with two hours before and after.
- `Oil_level`, `Caudal_impulses`, `Flowmeter` and `Pressure_switch` are left out, because they change almost only in exactly those hours and so give away the failures.
- `TP2` is left out. It is near 0 except while the compressor runs, so windows that hide those minutes have almost no spread and dominate the loss.
- The controller switches the compressor on near 8.07 bar and off near 10.13 bar. The planned command therefore tells the model part of the future pressure.

[`convert_metropt2.py`](examples/convert_metropt2.py) lists the other columns that it leaves out, and why.

## The gate

A tower is not always the best answer. On a machine that repeats a cycle, or one that is nearly linear, something simpler can be closer. The gate is a small network behind a trained tower. For every sensor and every sixth of the forecast it mixes five answers:

- the tower
- a linear model fitted on the past of this window
- the last cycle written on
- the last value
- the mean of the past

It sets the weights from how each answer did on the last 96 steps of the past. The tower itself is not changed. The gate works with 256 steps of past and 96 steps ahead.

No weights are included, neither of the tower nor of the gate. You fit both on your own logs. This toy run follows the training command above and shows only that the parts work together:

```bash
python examples/make_tiny_logs.py data/tiny-b
python -m physics_tower.gate_fit --run runs/tiny \
  --source data/tiny --source data/tiny-b --out runs/gate.pt
```

```python
import numpy as np
from physics_tower.gate import GatedForecaster

model = GatedForecaster.load("runs/tiny", "runs/gate.pt", device="cpu")
names = ["Pressure", "Oil_temperature", "Motor_current", "Compressor_on"]
x = np.random.default_rng(0).normal(size=(1, 4, 256 + 96))  # sensors first
quantiles, weights = model.forecast(x, sensors=3, names=names, step_seconds=10)
```

For real use, fit the gate on machines that the tower was not trained on, or it learns to trust the tower too much. [`gate_fit.py`](physics_tower/gate_fit.py) describes the weights and families of the sources.

### Measured result

We fitted a gate behind a tower of the default size and tested it on twelve public sets of recordings from real machines. The training data of the tower and of the gate is not part of this release, so the numbers cannot be reproduced from this repository alone. The tower was trained before `--machines` and the past-only reference were added. The table gives the mean absolute error over that of holding the last value, as a geometric mean over the sets. Lower is better.

| Sets | Tower alone | With the gate | Change, 95% interval |
|---|---|---|---|
| Seven daily sets | 0.745 | 0.604 | -18.8% [-20.7, -16.6] |
| Five final sets | 0.590 | 0.567 | -3.8% [-5.2, -2.3] |
| Final sets without MetroPT-3 | 0.783 | 0.749 | -4.3% [-6.0, -2.5] |

The limits of this result:

- Most of the gain on the daily sets comes from two sets with cycles. On the other ten sets the error falls by about 4%.
- MetroPT-3 is shown apart because the tower was very likely trained on data from the same compressor.
- Without MetroPT-3 the gate does not beat the Chronos models on the final sets. It is level with Chronos-2-small (-2.7% [-5.4, 0.1]) and behind Chronos-3-tiny (5.2% more error [2.7, 8.0]).
- On the daily sets it is level with Chronos-2-small (-3.8% [-9.9, 1.8]) and behind Chronos-3-tiny (6.4% more error [1.8, 13.3]).
- We had used these twelve sets many times to compare earlier models, so they are not a fresh test.
- Where a controller sets a command in answer to a sensor, the forecast can take the effect for the cause. Do not use it to predict what happens when an operator overrides a controller.

## How it works

1. Each signal is shifted and divided by its own mean and spread.
2. The window is cut into patches of 16 steps. One patch of one signal is one token.
3. The token also carries the level, the name, the role and the step length of its signal.
4. Blocks alternate. One attends along the patches of a signal, the next attends across the signals of a patch.
5. A linear head gives nine quantiles that cannot cross.

Pretraining hides all future sensor values and 15% of the past patches. With `--channel-mask-share` it also hides a whole sensor in some windows. The loss is the pinball loss on the hidden values. An optional second loss predicts the hidden states of the model itself.

| File | Content |
|---|---|
| [`model.py`](physics_tower/model.py) | Tokens, alternating blocks, quantile head |
| [`block.py`](physics_tower/block.py) | One transformer block |
| [`train.py`](physics_tower/train.py) | Batches, losses, training loop |
| [`long.py`](physics_tower/long.py) | Epochs, accumulated steps, averaged weights |
| [`feed.py`](physics_tower/feed.py) | Batches drawn in several processes |
| [`packing.py`](physics_tower/packing.py) | Narrow machines and short memories laid side by side |
| [`augment.py`](physics_tower/augment.py) | Other views of a recorded window |
| [`refs.py`](physics_tower/refs.py) | Which other recordings may serve as memory |
| [`near.py`](physics_tower/near.py) | Last recorded steps for the first forecast steps |
| [`response.py`](physics_tower/response.py) | Short path from the commands to the sensors |
| [`forecast.py`](physics_tower/forecast.py) | Load a run and forecast raw windows |
| [`logs.py`](physics_tower/logs.py) | Log folder format |
| [`gate.py`](physics_tower/gate.py) | The five answers, the gate, gated forecasts |
| [`gate_fit.py`](physics_tower/gate_fit.py) | Fit a gate on log folders |
| [`fitted.py`](physics_tower/fitted.py) | Linear model fitted on the past of one window |
| [`copying.py`](physics_tower/copying.py) | Last cycle of a signal, as an input of the model |
| [`gate_copying.py`](physics_tower/gate_copying.py) | Last cycle of a signal, written on, for the gate |
| [`sigreg.py`](physics_tower/sigreg.py) | Term that keeps the hidden states from collapsing |

## Related work

The design builds on [Chronos-2](https://arxiv.org/abs/2510.15821) for attention across signals and on [LeJEPA](https://arxiv.org/abs/2511.08544) for the optional loss.

## Licence

The code is under the [Apache License 2.0](LICENSE).
