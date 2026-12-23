# Physics tower

A transformer that forecasts the sensors of a machine from their past and from the commands planned for it. It has 30 million parameters at the default size, and each machine can bring its own list of sensors and commands.

This repository holds the model, the pretraining script and the tests. It holds no trained weights and no training data.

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

The tests and the small run below work without a GPU.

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
| [`forecast.py`](physics_tower/forecast.py) | Load a run and forecast raw windows |
| [`logs.py`](physics_tower/logs.py) | Log folder format |
| [`sigreg.py`](physics_tower/sigreg.py) | Term that keeps the hidden states from collapsing |

## Related work

The design builds on [Chronos-2](https://arxiv.org/abs/2510.15821) for attention across signals and on [LeJEPA](https://arxiv.org/abs/2511.08544) for the optional loss.

## Licence

No licence has been chosen yet. Until a licence file is added, all rights are reserved.
