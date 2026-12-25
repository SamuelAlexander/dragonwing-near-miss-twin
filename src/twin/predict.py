"""Where everyone will be in the next seconds, and which pairs are about to meet."""
from dataclasses import dataclass
from math import erf, sqrt

import numpy as np

from .geometry import gap_to_box

HORIZON, STEP = 3.0, 0.1
TIMES = np.arange(0, HORIZON + 1e-9, STEP)
PERSON_R = 0.25
TRUCK_L, TRUCK_W = 1.9, 1.15
NEAR = 1.5                    # metres from the truck's footprint: the distance we warn for
REACH = 14.0                  # metres; pairs farther apart cannot meet within the horizon
MIN_AGE = {"person": 0.8, "forklift": 1.0}    # seconds; a younger track's speed is still a guess
MAX_COAST = 0.5               # seconds without a box after which a track raises no new risk
MAX_RIDE = 0.1                # seconds a person may have sat in a moving truck's seat before it raises no risk: probably its driver
SURE = 0.0                    # the truck's speed must be this many sigma above zero
WANDER = {"person": 0.45, "forklift": 0.35}   # m/s2, spread added to the straight guess


def future(track, times=TIMES):
    """Positions (n, 2), headings (n,) and one-sigma radius (n,) at the given times ahead."""
    v = track.speed
    yaw = track.yaw if np.isfinite(track.yaw) else 0.0
    if track.kind == "forklift" and v > 0.25:
        # The present turn fades out over about a second; forklifts turn a corner, not a circle.
        tau = 1.2
        heading = yaw + track.turn * tau * (1 - np.exp(-times / tau))
        dt = np.diff(times, prepend=times[0])
        xy = track.xy + np.c_[np.cumsum(v * np.cos(heading) * dt), np.cumsum(v * np.sin(heading) * dt)]
    else:
        if v < 0.25:
            xy = np.repeat(track.xy[None], len(times), 0)
        else:
            xy = track.xy + times[:, None] * track.x[2:]
        heading = np.full(len(times), yaw)
    P = track.P
    var = (P[0, 0] + P[1, 1]) / 2 + times * (P[0, 2] + P[1, 3]) + times ** 2 * (P[2, 2] + P[3, 3]) / 2
    return xy, heading, np.sqrt(np.maximum(var, 0.01) + (WANDER[track.kind] * times ** 2 / 2) ** 2)


@dataclass
class Conflict:
    person: int
    forklift: int
    risk: float               # 0 to 1: chance of coming within NEAR metres
    when: float               # seconds until the predicted closest approach
    gap: float                # metres between them then
    where: tuple              # floor point between them then
    blind: bool               # the driver cannot see the person right now


def conflicts(tracks, plan=None, near=NEAR):
    fit = [t for t in tracks if t.age >= MIN_AGE[t.kind] and t.coast <= MAX_COAST]
    people = [t for t in fit if t.kind == "person" and t.ride <= MAX_RIDE]
    trucks = [t for t in fit if t.kind == "forklift" and t.speed > max(0.3, SURE * sqrt((t.P[2, 2] + t.P[3, 3]) / 2))]
    if not people or not trucks:
        return []
    P = np.array([p.xy for p in people])
    ahead, out = {}, []
    for f in trucks:
        near_by = np.flatnonzero(np.hypot(*(P - f.xy).T) < REACH)
        if not len(near_by):
            continue
        fx, fh, fs = future(f)
        for i in near_by:
            if i not in ahead:
                ahead[i] = future(people[i])
        px = np.array([ahead[i][0] for i in near_by])                  # people, times, 2
        ps = np.array([ahead[i][2] for i in near_by])
        gap = gap_to_box(px, fx[None], fh[None], TRUCK_L, TRUCK_W) - PERSON_R
        z = ((near - gap) / np.hypot(fs, ps)).max(1)
        when = gap.argmin(1)
        seen = plan.clear(np.repeat(f.xy[None], len(near_by), 0), P[near_by]) if plan is not None else None
        for n, i in enumerate(near_by):
            m = int(when[n])
            out.append(Conflict(people[i].id, f.id, 0.5 * (1 + erf(float(z[n]) / sqrt(2))), float(TIMES[m]),
                                float(gap[n, m]), tuple((px[n, m] + fx[m]) / 2),
                                bool(seen is not None and not seen[n])))
    return out


class Alarm:
    """Turns the frame-by-frame risk of each pair into alerts that start and end once."""

    def __init__(self, on=0.7, off=0.4, rise=0.2, fall=1.0):
        self.on, self.off, self.rise, self.fall = on, off, rise, fall
        self.state = {}       # pair -> [seconds above, seconds below, active, start time]
        self.time = None

    def step(self, time, found):
        dt = 0.0 if self.time is None else time - self.time
        self.time = time
        risk = {(c.person, c.forklift): c for c in found}
        started = []
        for pair in set(self.state) | set(risk):
            s = self.state.setdefault(pair, [0.0, 0.0, False, None])
            r = risk[pair].risk if pair in risk else 0.0
            s[0] = s[0] + dt if r >= self.on else 0.0
            s[1] = s[1] + dt if r < self.off else 0.0
            if not s[2] and r >= self.on and s[0] >= self.rise:
                s[2], s[3] = True, time
                started.append(risk[pair])
            elif s[2] and s[1] >= self.fall:
                s[2] = False
        self.state = {k: v for k, v in self.state.items() if v[2] or v[0] > 0}
        return started

    def active(self):
        return {k for k, v in self.state.items() if v[2]}
