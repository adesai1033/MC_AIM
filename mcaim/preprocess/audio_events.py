"""Audio event detection.

The whole reward path rests on this module. ``random.successful_hit`` is played
client-side to the *shooter* when their arrow connects, so a reliable detector
turns a sparse, delayed outcome into a sharply timestamped one -- which is what
makes precise credit assignment possible at all.

The detector is stubbed behind a clean interface here. Phase 1 calibrates a
real implementation against privileged hit logs and *measures precision and
recall*. That measurement is a gate, not a formality: below roughly 95%
precision the reward signal is noise and no amount of RL training will recover
from it. The brief's fallback -- taking hits from the logging plugin instead --
is selected by swapping the implementation behind this interface, changing
nothing upstream.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..config import AudioConfig
from ..types import AudioChunk, AudioEvent, AudioEventKind


class AudioEventDetector(ABC):
    @abstractmethod
    def process(self, chunks: list[AudioChunk]) -> list[AudioEvent]:
        """Consume audio and emit timestamped events."""

    def reset(self) -> None:
        return None


class NullAudioDetector(AudioEventDetector):
    """Detects nothing. For paths where events arrive out-of-band."""

    def process(self, chunks: list[AudioChunk]) -> list[AudioEvent]:
        return []


class BandEnergyDetector(AudioEventDetector):
    """Band-energy onset detector -- a real but provisional implementation.

    Each tracked sound gets a frequency band and an energy threshold; an event
    fires on a rising edge, with a refractory period to avoid double-triggering
    on one sound's decay.

    The 1.8 hit ding is a short high-frequency transient, which makes it
    unusually separable from combat ambience -- the reason this approach is
    plausible before resorting to a matched filter or a learned classifier.
    Band edges below are placeholders pending Phase 1 calibration against real
    captured audio.
    """

    BANDS: dict[AudioEventKind, tuple[float, float, float]] = {
        # kind: (f_lo Hz, f_hi Hz, energy threshold)
        AudioEventKind.HIT_DING: (2000.0, 6000.0, 0.02),
        AudioEventKind.OWN_HURT: (200.0, 900.0, 0.03),
        AudioEventKind.OPPONENT_BOW: (900.0, 2000.0, 0.02),
    }

    def __init__(self, cfg: AudioConfig, refractory_ms: float = 120.0):
        self.cfg = cfg
        self.refractory_ns = int(refractory_ms * 1e6)
        self._last_fire: dict[AudioEventKind, int] = {}
        self._above: dict[AudioEventKind, bool] = {}

    def reset(self) -> None:
        self._last_fire.clear()
        self._above.clear()

    def process(self, chunks: list[AudioChunk]) -> list[AudioEvent]:
        events: list[AudioEvent] = []
        for chunk in chunks:
            mono = chunk.samples.mean(axis=1) if chunk.samples.ndim == 2 else chunk.samples
            if mono.size < 32:
                continue
            spectrum = np.abs(np.fft.rfft(mono * np.hanning(mono.size)))
            freqs = np.fft.rfftfreq(mono.size, 1.0 / chunk.sample_rate)
            total = spectrum.sum() + 1e-9

            for kind, (lo, hi, thresh) in self.BANDS.items():
                mask = (freqs >= lo) & (freqs < hi)
                energy = float(spectrum[mask].sum() / total)
                was_above = self._above.get(kind, False)
                is_above = energy > thresh
                self._above[kind] = is_above

                if is_above and not was_above:
                    last = self._last_fire.get(kind, 0)
                    if chunk.t_ns - last >= self.refractory_ns:
                        self._last_fire[kind] = chunk.t_ns
                        events.append(AudioEvent(chunk.t_ns, kind, min(1.0, energy / thresh)))
        return events


def build_detector(name: str, cfg: AudioConfig) -> AudioEventDetector:
    if name in ("null", "synthetic"):
        return NullAudioDetector()
    if name == "band_energy":
        return BandEnergyDetector(cfg)
    raise ValueError(f"unknown audio detector '{name}'")
