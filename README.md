# snake-ai

A Deep Q-Network snake trainer written in C. It runs in a plain terminal: it can
render the game while it learns, train headless with several parallel actors, stop
at any time, and resume from exactly where it left off. A CPU backend is always
available; a CUDA backend for the same network is optional.

```
  ep 1240 | step 118,432 | eps 0.412 | score avg10 6.3 best 14 | upd 118,208 | loss 3.821 | cpu | 845 st/s
                ..:-=+*#%@%=+*#%@%#*+=:-..
```

## Features

- DQN with a 14-128-128-4 MLP, double DQN targets, Huber-clipped TD error and Adam.
- Terminal renderer (single buffered write per frame, no flicker) with colours and a score sparkline.
- Parallel training: N environment actors share one replay buffer; the learner is paced by back-pressure so actors never run more than `--max-lag` steps ahead of the weights they are feeding.
- Crash-safe checkpoints: written to a temp file and atomically renamed. Checkpoints carry weights, target weights, Adam moments, the replay buffer (optional), epsilon, step/episode counters and the full run configuration.
- Configurable reward shaping (`sparse`, `shaped`, `survival` or per-term overrides).
- CSV episode log for plotting, per-episode end reason (`wall`, `self`, `win`, `timeout`).
- Optional CUDA backend with a `selftest` command that numerically compares it against the CPU reference.
- Unit tests: environment invariants over random roll-outs, collision rules, ring-buffer semantics, numeric gradient checking, DQN updates and a checkpoint round trip.
- Human play mode: drive the snake yourself with WASD.

## Build

Requires a C11 compiler. No third-party dependency, no build system beyond a
one-line compiler invocation.

```bash
# Linux / macOS / MSYS2
make                 # -> ./snake-ai
make test            # unit tests

# Windows (MinGW gcc), from PowerShell
./scripts/build.ps1            # -> .\snake-ai.exe
./scripts/build.ps1 -Native    # locally tuned (-march=native -ffast-math, ~1.4x faster)
```

`-march=native` is never enabled by default so binaries stay portable. Expect
roughly 1.4x on the training step and up to 5x on batched forwards.

### CUDA

```bash
# needs nvcc; CUDA_ARCH optional, e.g. CUDA_ARCH=sm_86
sh scripts/build_cuda.sh
./snake-ai selftest --device cuda    # compares forward pass and one Adam step vs CPU
```

## Quick start

```bash
./scripts/train.sh                 # 12x12 board, 4 actors, 250k steps, logs to runs/train.csv
./scripts/play.sh                  # watch models/snake-12.dqn play
```

Equivalent by hand:

```bash
./snake-ai train --workers 4 --width 12 --height 12 --steps 250000 \
  --min-replay 3000 --eps-decay 200000 --save models/snake-12.dqn \
  --save-every 25000 --save-replay 0 --log runs/train.csv
```

## Training

`snake-ai train [options]`, see `snake-ai help` for the full list.

| option | meaning |
| --- | --- |
| `--width N --height N` | board size (default 20x20) |
| `--max-steps N` | per-episode step cap, default `4 * area` |
| `--workers N` | parallel actors (default 4) |
| `--steps N` / `--episodes N` | stop condition in env steps or episodes (default unlimited, Ctrl+C also works) |
| `--hidden N` | hidden width, both layers (default 128) |
| `--buffer N` | replay capacity (default 100k) |
| `--batch N` | gradient batch (default 32) |
| `--min-replay N` | transitions required before the first update |
| `--gamma F --lr F` | discount 0.95, Adam learning rate 1e-3 |
| `--eps-start/--eps-end/--eps-decay` | linear epsilon schedule, 1.0 -> 0.05 over 200k steps |
| `--target-sync N` | gradient steps between target-network copies (default 500) |
| `--max-lag N` | actor back-pressure window in env steps (0 disables) |
| `--train-every N [--train-every-den M]` | gradient steps per env step (default 1/1) |
| `--double-dqn 0\|1`, `--huber F` | target construction and TD clipping |
| `--reward-profile ...` | `sparse`, `shaped` (default), `survival`, `custom` (keep explicit overrides) |
| `--device cpu\|cuda` | compute backend |
| `--visual` / `--headless` | render during training; `--visual` forces 1 worker |
| `--fps N` | playback/training render frame rate (default 30) |
| `--seed N` | RNG seed for data collection, sampling and init (default 42) |
| `--save PATH`, `--save-every N`, `--save-replay 0\|1`, `--keep-checkpoints` | checkpoint behaviour; the flag keeps a numbered `<path>.step<N>.dqn` snapshot alongside the latest |
| `--resume PATH` (alias `--model`) | continue a run |
| `--log PATH` | per-episode CSV |
| `--quiet` | no banner and no live HUD (for CI/log files) |

The live HUD shows total env steps, current epsilon, the 10-episode mean score,
the best score, update count, TD loss, device and steps per second. The line below
it is a sparkline of the last 40 episode scores.

### Reward shaping

| profile | food | death | per step | closer | notes |
| --- | --- | --- | --- | --- | --- |
| `sparse` | +1 | -1 | 0 | 0 | pure game signal, slow to learn |
| `shaped` | +10 | -10 | -0.01 | +0.2 | default; distance-to-food shaping |
| `survival` | +10 | -5 | +0.005 | +0.1 | rewards staying alive |

Individual terms can be overridden with `--reward-food`, `--reward-death`,
`--reward-step`, `--reward-closer`, `--reward-win`. Shaping is a potential-style
term: it is applied on every non-terminal step as `closer * (old_dist - new_dist)`.
Eating resets the distance baseline, and a self-collision or wall hit ends the
episode with the death term. Filling the whole board pays the win bonus.

## Checkpoints and resume

```bash
./snake-ai train --steps 100000 --save models/run.dqn --save-every 20000
# ... later, after Ctrl+C or an exit ...
./snake-ai train --resume models/run.dqn --steps 200000 --save models/run.dqn
./snake-ai info --model models/run.dqn      # header, shape, counters, rewards, buffer size
```

`Ctrl+C` is handled cleanly: actors are stopped, the final checkpoint is written
and a summary is printed. The epsilon schedule is a function of total env steps,
so resuming continues on the same schedule. Store the replay buffer inside the
checkpoint (`--save-replay 1`, default) for a bit-exact continuation, or turn it
off to keep the model file around 200 KB; the agent then starts with an empty
buffer but keeps its weights.

## Play and human mode

```bash
./snake-ai play --model models/snake-12.dqn --fps 15     # watch the policy
./snake-ai play --model models/snake-12.dqn --episodes 5 --headless   # score only
./snake-ai human --width 12 --height 12                  # play yourself, WASD
```

Play mode uses the board size stored in the checkpoint unless `--width/--height`
are given. Keys: `q` quit, `p` pause, `r` restart.

## How it works

**State (14 floats).** Three danger bits (straight, right, left relative to the
heading, including the tail cell that is about to move away), heading one-hot,
sign of the food delta, normalised food delta, normalised Manhattan distance,
snake length / area, and starvation clock (`steps_since_food / area`). Everything
is relative to the head, so the same weights work anywhere on the board.

**Actions.** Four absolute moves; a reverse into the neck is ignored instead of
being fatal, matching classic snake rules.

**Network.** `14 -> hidden -> hidden -> 4`, ReLU, Glorot-uniform init from a
seeded xorshift32 RNG so CPU and CUDA builds start from identical weights.

**Learning.** One gradient step per environment step (`--train-every N/M` to
change the ratio). Targets are double-DQN: the online network picks the argmax
action of the next state, the target network evaluates it; Huber clipping
(`--huber 1.0`, MSE at 0) limits the TD gradient; Adam with bias correction
follows the summed batch gradient. The target network is copied every
`--target-sync` updates.

**Parallel actors.** Each actor owns its environment, RNG and a local copy of the
weights. The learner increments a generation counter after every update; actors
re-copy the weights when they notice a new generation, so forward passes never
race with the optimizer. Actors push transitions under a short buffer lock and
are throttled by `--max-lag` so the data they produce is close to the policy being
trained. Only the batch copy-out happens under the replay lock; the arithmetic
runs unlocked, so actors are never stalled for a whole gradient step.

**Determinism.** `--seed` fixes data collection, sampling and initialisation.
Multiple threads make wall-clock ordering non-deterministic, but the learning
trajectory stays reproducible for `--workers 1`.

## Performance

Measured on one core of a 16-thread desktop CPU (gcc, batch 32, 128-128 MLP):

| build | gradient steps/s | batched forwards/s |
| --- | --- | --- |
| `-O3` | ~640 | ~1,900 |
| `-O3 -march=native -ffast-math` | ~920 | ~10,600 |

A 12x12 policy is trained in a few minutes on CPU. The GPU backend is included
because the task asked for it and because it makes larger networks and batches
viable; for this tiny MLP on a modern CPU the kernel launch and host-device copy
overhead usually outweighs the matmul, so treat CUDA as the "scaling" path rather
than a shortcut. `selftest --device cuda` prints the numeric agreement between the
two implementations so you can verify your own card before trusting it.

## Results

`models/snake-12.dqn` is the shipped checkpoint: a 12x12 board, trained on CPU
for 600,173 environment steps over 12,812 episodes (2 actors, `shaped` reward,
double DQN, Adam lr 1e-3, gamma 0.95, epsilon 1.0 -> 0.05 over 400k steps,
replay buffer 100k).

Greedy evaluation (no exploration, 20 headless episodes):

| metric | value |
| --- | --- |
| mean score | 21.35 |
| median score | 21 |
| best episode | 35 |
| training best score | 39 |

Reproduce the run:

```bash
./snake-ai train --workers 2 --width 12 --height 12 --steps 600000 \
  --min-replay 3000 --eps-decay 400000 \
  --save models/snake-12.dqn --save-replay 0 --log runs/train-12x12.csv
```

The policy mostly dies from self-collision; it can hold its own in open space
but still cuts itself off on tighter loops. Longer training, a larger hidden
layer, or the `survival` profile will close that gap.

## Tests

```bash
make test
```

Covers:

- 300 random episodes on an 8x8 board: body uniqueness, bounds, food never on the
  snake, observation ranges, a terminal reason for every episode
- wall, self-collision, reverse-input guard and step-cap truncation
- ring buffer capacity and sampling of only recent transitions
- every MLP parameter checked against central-difference numeric gradients
- DQN updates: countered updates, finite loss, weights actually change
- checkpoint save/load: identical weights, target weights, replay shape and counters

## Project layout

```
src/env.c        rules, observation encoding, reward shaping
src/net.c        backend dispatch, shape validation
src/net_cpu.c    reference MLP: forward, backprop, Adam
src/net_cuda.cu  CUDA kernels for the same MLP (optional, -DSNAKE_CUDA)
src/replay.c     ring buffer of transitions
src/dqn.c        targets, batch updates, epsilon-greedy
src/ckpt.c       binary checkpoint format
src/train.c      actors, learner loop, back-pressure, HUD, CSV
src/play.c       playback and human mode
src/port.c       threads, monotonic clock, raw keyboard, ANSI, mkdir
tests/           unit tests
scripts/         build / train / play helpers (bash and PowerShell)
```

## Checkpoint format

`v1`, little-endian: a fixed header (magic `SNKAIC1`, version, shapes, counters),
the serialised `Config`, then online weights, target weights, Adam `m`, Adam `v`,
and optionally the replay buffer. Saves go to `<path>.tmp` and are renamed into
place. `snake-ai info --model <file>` reads only the header and the config, so it
is instant even for a 13 MB checkpoint with a replay buffer.

## License

MIT.
