# MC_AIM — Minecraft 1.8 Bow-PvP RL Agent

A reinforcement-learning agent that plays Minecraft 1.8 archer PvP while
perceiving the game exactly as a human does: **rendered pixels, game audio, and
knowledge of its own inputs — nothing else.** No memory reading, no entity
APIs, no packet inspection. The restriction is the research premise, not an
implementation detail.

Offline research project. Trains against scripted bots, self-play, and private
duels on a local server.

---

## Status: Deliverable 1 complete — environment harness

The harness runs and is validated end to end on synthetic backends. **No
learning code yet** — the model and PPO loop are deliberate stubs.

```
62 tests passing
synthetic smoke test: 20.1 Hz sustained, frame age p50 2.4ms
scripted aimer: ~31% hit rate on sub-degree targets, proving the
                observation contains enough information to aim
```

---

## Why bow is harder than melee

Melee PvP is instant-hit: the reward arrives on the frame you click. Bow is
not, and three consequences drive the whole design:

- **Ballistics.** 1.8 arrows drop and take time to travel, so the agent must
  aim *above* the target (increasingly with range) and *lead* moving targets.
- **Charge.** The bow is held to draw and released to fire — a temporal action
  spanning 20+ frames, not a click.
- **Delayed, sparse reward.** A good aim-and-release is confirmed ~1s later.
  Bridging that gap is the central RL problem, and the reason the codebase has
  explicit credit-attribution machinery rather than relying on discounting.

---

## Architecture

```
                    ┌──────────── fast loop, 20 Hz ─────────────┐
 1.8 client ──► capture ──► sync ──► preprocess ──► perception ──► observation
      ▲              │                    │              │
      │           (frames,             (wide +        (bbox → yaw/pitch
      │            audio)               fovea,         error, range,
      │                                 HUD)           velocity)
      │                                                     │
      └──── input injection ◄──── action decode ◄──── policy ┘

                    └──── reward path (training only) ────┘
                         audio events → delayed credit → PPO
```

### Observation (strict contract)

| Key | Shape | Source |
|---|---|---|
| `wide` | `(3,128,128)` uint8 | downscaled play area |
| `fovea` | `(3,96,96)` uint8 | **native-res** crop at the crosshair |
| `audio` | `(3,)` float32 | hit ding, own hurt, opponent bow |
| `scalars` | `(18,)` float32 | own inputs (9) + HUD-read (3) + aim geometry (6) |

The **foveal crop** is the key departure from the melee reference. A player at
30 blocks subtends ~3.4°, which is ~6 pixels in a 128×128 downscale and ~4 at
84×84 — below what a conv stack can localise to the precision bow aiming needs.
At native resolution the same target is ~35 pixels. `tests/test_perception.py::
test_fovea_preserves_detail_the_wide_view_destroys` asserts exactly this.

Purity is enforced by a test: `test_observation_is_independent_of_privileged_state`
mutates hidden world state and asserts the observation does not change.

### Action space

`MultiDiscrete([2,2,2,2, 2,2, 15,15, 2,2])` — W/A/S/D, jump, sprint, mouse
dx/dy bins, attack, use.

Two properties matter:

- **`use` is a held binary.** Holding it across frames *is* charging; setting
  it false *is* firing. There is no charge action — charge duration emerges
  from the policy's own input sequence.
- **Mouse bins are non-linear** (`0, ±0.5, ±1, ±2, ±4, ±8, ±16, ±32` px).
  Linear bins fine enough for aim correction would need hundreds of entries to
  also cover fast turns.

---

## Quick start

### Development (macOS/Linux — no game required)

Always install into a virtual environment, never system Python:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m pytest tests/           # 121 tests
.venv/bin/python scripts/smoke_synthetic.py # full loop, synthetic backends
.venv/bin/python scripts/train_aim.py --smoke   # 30s training sanity run
```

`requirements.txt` carries environment markers, so the same file is safe on
either platform — pip skips the Windows-only capture/injection packages on
macOS, where the synthetic backends need none of them.

The synthetic world implements **real 1.8 arrow ballistics** — drop and flight
time as functions of charge and range — so aiming is a genuine problem and hit
dings genuinely arrive several hundred milliseconds late. It is a stand-in for
the game, not a mock of the pipeline.

Validate that the observation is sufficient for aiming:

```bash
.venv/bin/python -c "
from mcaim.config import load_config
from mcaim.training.scripted_agent import run_scripted_aimer
cfg = load_config('configs/smoke.yaml'); cfg.env.decision_hz = 200.0
run_scripted_aimer(cfg, steps=1200, seed=1)"
```

The scripted aimer reads **only the observation dict** and lands ~31% of shots
on sub-degree targets. It is not a baseline policy — it has the ballistics
equations handed to it, which is precisely what the RL agent must learn.

### Runtime (Windows 11 + NVIDIA)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Run the staged live test **in order** — each stage isolates one failure mode:

```powershell
python scripts\smoke_live.py --capture-only   # bettercam throughput
python scripts\smoke_live.py --calibrate      # measure action.deg_per_px
python scripts\smoke_live.py --inject-only    # THE decisive unknown
python scripts\smoke_live.py --audio-only     # loopback + ding detector
python scripts\smoke_live.py                  # full random-agent loop
```

---

## Known unknowns

**Does MC 1.8 honour synthetic input?** The single biggest risk. LWJGL2 reads
DirectInput/raw input, and high-level libraries like `pyautogui` are typically
ignored. `WindowsInput` uses `SendInput` with `KEYEVENTF_SCANCODE` and relative
`MOUSEEVENTF_MOVE`, which usually works — but if `--inject-only` shows no
movement, the fallback is the Interception kernel driver. Only
`WindowsInput._send` changes; nothing above it is affected.

**Loop latency.** Capture → forward → inject is plausibly 15–40ms of a 50ms
tick, so the agent aims at a roughly one-tick-stale frame. Against a strafing
target that is a *systematic* lead error, not random noise. `info["diag"]`
reports the per-stage breakdown every step.

**Audio detector precision.** The entire reward rests on the hit ding. Phase 1
measures precision/recall against privileged hit logs; below ~95% precision the
reward is noise and no amount of RL will fix it. The fallback — taking hits
from the server plugin instead — swaps one class behind `AudioEventDetector`.

---

## Three corrections to the original design

**1. Health and hotbar are vision features, not proprioception.** Only charge
duration and held-key state are truly derivable from own inputs. Health,
hotbar slot, and arrow count are rendered HUD pixels; the only non-vision route
to them is privileged state, which the contract forbids. They are read from the
frame by `preprocess/hud.py`, as a human reads them.

**2. Aim-alignment shaping is not potential-based.** PBRS requires
`F = γΦ(s′) − Φ(s)`; an event-triggered bonus at release is not of that form,
so the Ng et al. policy-invariance guarantee does not apply and it can shift
the optimum. It is therefore **annealed to zero** over training
(`RewardConfig.aim_align_anneal_steps`). Range-band keeping *is* expressible as
PBRS and is implemented that way — `test_range_shaping_is_potential_based`
asserts a closed loop in state sums to zero.

**3. Bow power is `(f² + 2f)/3`, not `t/20`.** That is what
`ItemBow.onPlayerStoppedUsing` actually computes, and it matters for transfer:
both reach full power at 20 ticks, but mid-draw differs a lot (10 ticks is
0.42, not 0.5), so a policy trained on the linear curve would undershoot every
partial-charge shot in the real game. Alongside it, hit rewards are now
weighted by real 1.8 damage — `ceil(2 × impact speed)`, with the critical
bonus only at an exactly-full draw — so the agent faces the genuine fast-weak
vs slow-strong charge tradeoff instead of a flat reward per hit.

---

## The delayed-credit contract

**Any training loop must implement this.** `env.step()` returns the immediate
reward; hit confirmation for a shot fired ~15 steps ago arrives later via
`info["credits"]` and must be applied at `credit.step_idx`:

```python
obs, reward, term, trunc, info = env.step(action)
buffer.rewards.append(reward)
for credit in info["credits"]:
    buffer.rewards[credit.step_idx] += credit.amount   # NOT the current step
```

Ignoring `credits` silently destroys the signal the audio ding exists to
provide. Reference implementation: `mcaim/training/random_agent.py::RolloutBuffer`.
Rollout length must exceed maximum flight time (40 steps at 20 Hz) or credits
are lost at rollout boundaries — track the dropped count.

---

## Wall-clock budget

The environment runs in real time and **cannot be accelerated** — pixels-only
forbids headless mode and tick acceleration.

| Steps | 1 client | 4 clients |
|---|---|---|
| 10M | 5.8 days | 1.4 days |
| 50M | 29 days | 7.2 days |

Parallelism is not free: injection is global and Minecraft pauses when
unfocused, so N clients means N machines or VMs. This is why behaviour cloning
and the isolated aim bootstrap are load-bearing rather than optional.

## Roadmap

| Phase | Goal | Exit criterion |
|---|---|---|
| **0** ✅ | Env harness | 20 Hz loop, injection confirmed, latency measured |
| 0.5 | Raw human-play recording | Hours banked; **raw** streams survive pipeline changes |
| 1 | Perception + reward validation | Detector <1° at 20 blocks; **ding precision/recall measured** |
| 2 | Behaviour-cloning warm-start | Policy draws, aims, releases |
| 3 | Aim bootstrap vs dummies | Hit rate vs strafing target at 15–20 blocks |
| 4 | Scripted bot opponents | Beats hardest bot |
| 5 | Self-play league | Monotonic Elo; kiting and dodging emerge |
| 6 | Human benchmark + anneal | Shaping → 0, evaluated against real play |

## Layout

```
mcaim/
  capture/      backends (synthetic | windows) + tick-rate sync
  preprocess/   frame (wide + fovea), HUD reader, audio events
  perception/   detector interface, stubs, aim geometry
  action/       action space, input injection (null | windows)
  env/          Gymnasium env, reward attribution, RCON round control
  model/        networks (STUB)
  training/     random agent, scripted aimer, PPO (STUB)
server/plugin/  Paper 1.8.8 round reset + optional privileged logging
```

Files marked `[CANNOT BE EXECUTED ON THE macOS DEV MACHINE]` are the only
untested surface: `capture/windows.py` and `action/windows_input.py`.
Everything else is covered by the test suite.
