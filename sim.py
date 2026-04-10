"""
Martian environment model:
  - Gravity:       3.72 m/s^2
  - Atmosphere:    ~0.015 kg/m^3 (1.2 % of Earth sea-level)
  - Wind coupling: ~60x weaker than Earth for same wind speed
  - Aerodynamic drag on unpowered vehicle: negligible
  - Ambient temperature: typically -60 to -95 deg C at Jezero crater

Ingenuity-class vehicle parameters:
  - Mass:          ~1.8 kg
  - Rotor span:    1.2 m (coaxial)
  - Hover power:   ~350 W (high RPM needed in thin atmosphere)
  - Usable energy: ~130 kJ (36 Wh lithium-ion, thermally managed)
  - Flight endurance: 90-170 s depending on profile
  - Max horiz speed: ~10 m/s
  - Max vert speed:  ~3 m/s
  - Max altitude:    ~12 m AGL (navigation camera limit)
"""

import copy, math, random
import numpy as np
import pandas as pd

# ── Action schema ───────────────────────────────────────────────

ACTION_SCHEMA = {
    "env_setup": {
        "params_required": [],
        "params_optional": {"temp_C": "float, ambient temperature (default -60)"},
        "until_allowed": ["none"],
        "doc": "Set Martian environment parameters before flight.",
    },
    "set_wind": {
        "params_required": [],
        "params_optional": {},
        "params_is_vector": True,
        "until_allowed": ["none"],
        "doc": "Set constant wind vector [x,y,z] m/s.",
    },
    "ramp_wind": {
        "params_required": ["start", "end", "duration_s"],
        "params_optional": {},
        "until_allowed": ["none"],
        "doc": "Linearly ramp wind from start to end over duration_s.",
    },
    "inject_gust": {
        "params_required": ["delta", "rise_s", "hold_s", "fall_s"],
        "params_optional": {},
        "until_allowed": ["none"],
        "doc": "Inject a trapezoidal gust/dust-devil profile.",
    },
    "set_battery_state": {
        "params_required": ["usable_energy_fraction"],
        "params_optional": {},
        "until_allowed": ["none"],
        "doc": "Set battery usable fraction (0-1).",
    },
    "arm": {
        "params_required": [],
        "params_optional": {},
        "until_allowed": ["none"],
        "doc": "Arm rotors (spin-up).",
    },
    "disarm": {
        "params_required": [],
        "params_optional": {},
        "until_allowed": ["none"],
        "doc": "Disarm rotors.",
    },
    "takeoff": {
        "params_required": ["z_m"],
        "params_optional": {"heading_deg": "float"},
        "until_allowed": ["settled", "none"],
        "doc": "Arm and climb to z_m AGL.",
    },
    "waypoint": {
        "params_required": ["x_m", "y_m", "z_m"],
        "params_optional": {"heading_deg": "float"},
        "until_allowed": ["settled", "in_transit", "none"],
        "doc": "Fly to (x,y,z). until=settled waits for convergence.",
    },
    "hold": {
        "params_required": [],
        "params_optional": {
            "x_m": "float", "y_m": "float", "z_m": "float",
            "heading_deg": "float", "duration_s": "float (fallback: timeout_s)",
        },
        "until_allowed": ["none"],
        "doc": "Hold position for duration_s seconds.",
    },
    "land": {
        "params_required": [],
        "params_optional": {},
        "until_allowed": ["disarmed", "settled", "none"],
        "doc": "Descend to surface and disarm.",
    },
}


def validate_sequence(sequence: list[dict]) -> list[str]:
    """Return list of error strings. Empty list = valid."""
    errors = []
    for i, step in enumerate(sequence):
        tag = f"step[{i}]"
        if "action" not in step:
            errors.append(f"{tag}: missing 'action' key")
            continue
        action = step["action"]
        if action not in ACTION_SCHEMA:
            errors.append(f"{tag}: unknown action '{action}'")
            continue
        schema = ACTION_SCHEMA[action]
        until = step.get("until", "none")
        if until not in schema["until_allowed"]:
            errors.append(f"{tag} ({action}): until='{until}' not in {schema['until_allowed']}")
        params = step.get("params", {})
        if schema.get("params_is_vector"):
            if not isinstance(params, (list, tuple)) or len(params) != 3:
                errors.append(f"{tag} ({action}): params must be [x,y,z] vector")
        else:
            for rp in schema["params_required"]:
                if rp not in params:
                    errors.append(f"{tag} ({action}): missing required param '{rp}'")
        ts = step.get("timeout_s", 1.0)
        if not isinstance(ts, (int, float)) or ts <= 0:
            errors.append(f"{tag} ({action}): timeout_s must be positive number")
    return errors


# ── Mars constants ──────────────────────────────────────────────

MARS_GRAVITY       = 3.72          # m/s^2
MARS_ATM_RATIO     = 0.012         # rho_mars / rho_earth
WIND_COUPLING      = 0.004         # acceleration per m/s of wind (thin atmosphere)
DRAG_XY_DISARMED   = 0.008         # negligible aero drag on Mars
DRAG_Z_DISARMED    = 0.005
COLD_PENALTY_BELOW = -70.0         # extra heater power below this temp (deg C)


# ── Simulator ───────────────────────────────────────────────────

class SimpleDroneSim:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        self.t = 0.0
        self.dt = 0.05
        self.pos = np.array([0.0, 0.0, 0.0], dtype=float)
        self.vel = np.array([0.0, 0.0, 0.0], dtype=float)
        self.heading_deg = 0.0
        self.yaw_rate_dps = 0.0
        self.target_pos = self.pos.copy()
        self.target_heading_deg = 0.0
        self.armed = False
        self.on_ground = True
        self.ambient_C = -60.0          # Jezero crater typical
        self.temp_C = self.ambient_C
        self.wind = np.array([0.0, 0.0, 0.0], dtype=float)
        self._wind_ramp = None
        self._gust = None
        self.usable_energy_fraction = 1.0
        self.E_usable_J = 130_000.0     # ~36 Wh
        self.E_used_J = 0.0
        self.battery_dead = False
        self.trace = []

        # Ingenuity-class dynamics limits
        self.max_acc_xy = 4.0       # limited thrust margin
        self.max_acc_z  = 5.0
        self.max_speed_xy = 10.0
        self.max_speed_z  = 3.0
        self.max_yaw_rate = 90.0

        # PD gains (tuned for Mars gravity / vehicle response)
        self.kp_xy = 1.0;  self.kd_xy = 1.4
        self.kp_z  = 1.8;  self.kd_z  = 1.8
        self.kp_yaw = 6.0; self.kd_yaw = 1.5

        # settle criteria
        self.settle_pos = 0.35
        self.settle_speed = 0.18
        self.settle_time_required = 1.0

    @staticmethod
    def _wrap_deg(a):
        return (a + 180.0) % 360.0 - 180.0

    def _update_wind(self):
        w = self.wind.copy()
        if self._wind_ramp is not None:
            t0, dur = self._wind_ramp["t0"], self._wind_ramp["dur"]
            if self.t >= t0 + dur:
                w = np.array(self._wind_ramp["end"], dtype=float)
                self.wind = w
                self._wind_ramp = None
            elif self.t >= t0:
                alpha = (self.t - t0) / dur
                w = (1 - alpha) * np.array(self._wind_ramp["start"], dtype=float) \
                    + alpha * np.array(self._wind_ramp["end"], dtype=float)
                self.wind = w
        if self._gust is not None:
            t0 = self._gust["t0"]
            rise, hold, fall = self._gust["rise"], self._gust["hold"], self._gust["fall"]
            delta = np.array(self._gust["delta"], dtype=float)
            tt = self.t - t0
            if tt < 0:
                amp = 0.0
            elif tt <= rise:
                amp = tt / max(rise, 1e-6)
            elif tt <= rise + hold:
                amp = 1.0
            elif tt <= rise + hold + fall:
                amp = max(0.0, 1 - (tt - rise - hold) / max(fall, 1e-6))
            else:
                self._gust = None
                amp = 0.0
            w = w + amp * delta
        jitter = 0.08
        w = w * (1.0 + (self.rng.random() * 2 - 1) * jitter)
        return w

    def _settled_condition(self):
        dist = float(np.linalg.norm(self.target_pos - self.pos))
        speed = float(np.linalg.norm(self.vel))
        return dist <= self.settle_pos and speed <= self.settle_speed

    def _energy_remaining_J(self):
        return max(0.0, self.usable_energy_fraction * self.E_usable_J - self.E_used_J)

    def _battery_soc(self):
        E_initial = self.usable_energy_fraction * self.E_usable_J
        if E_initial <= 0:
            return 0.0
        return max(0.0, 1.0 - self.E_used_J / E_initial)

    def _step_physics(self, dt):
        if self._energy_remaining_J() <= 0 and self.armed:
            self.battery_dead = True
            self.armed = False

        wind = self._update_wind()
        err = self.target_pos - self.pos
        acc_cmd = np.zeros(3, dtype=float)
        acc_cmd[0] = self.kp_xy * err[0] - self.kd_xy * self.vel[0]
        acc_cmd[1] = self.kp_xy * err[1] - self.kd_xy * self.vel[1]
        acc_cmd[2] = self.kp_z  * err[2] - self.kd_z  * self.vel[2]

        # Wind force: very weak on Mars (thin atmosphere)
        acc_wind = np.array([WIND_COUPLING * wind[0],
                             WIND_COUPLING * wind[1], 0.0])
        acc = acc_cmd + acc_wind

        if not self.armed:
            # Freefall under Mars gravity, negligible aero drag
            acc[:] = 0.0
            acc[0] = -DRAG_XY_DISARMED * self.vel[0] + acc_wind[0]
            acc[1] = -DRAG_XY_DISARMED * self.vel[1] + acc_wind[1]
            if self.pos[2] > 0.0:
                acc[2] = -MARS_GRAVITY - DRAG_Z_DISARMED * self.vel[2]
            else:
                acc[2] = 0.0
            self.vel += acc * dt
            self.pos += self.vel * dt
            if self.pos[2] <= 0.0:
                self.pos[2] = 0.0
                if self.vel[2] < 0:
                    self.vel[2] = 0.0
                self.vel[0] *= 0.5     # ground friction
                self.vel[1] *= 0.5
        else:
            acc[0] = float(np.clip(acc[0], -self.max_acc_xy, self.max_acc_xy))
            acc[1] = float(np.clip(acc[1], -self.max_acc_xy, self.max_acc_xy))
            acc[2] = float(np.clip(acc[2], -self.max_acc_z,  self.max_acc_z))
            self.vel += acc * dt
            self.vel[0] = float(np.clip(self.vel[0], -self.max_speed_xy, self.max_speed_xy))
            self.vel[1] = float(np.clip(self.vel[1], -self.max_speed_xy, self.max_speed_xy))
            self.vel[2] = float(np.clip(self.vel[2], -self.max_speed_z,  self.max_speed_z))
            self.pos += self.vel * dt
            if self.pos[2] < 0.0:
                self.pos[2] = 0.0
                if self.vel[2] < 0:
                    self.vel[2] = 0.0
                self.vel[0] *= 0.5
                self.vel[1] *= 0.5

        self.on_ground = self.pos[2] <= 0.01

        yaw_err = self._wrap_deg(self.target_heading_deg - self.heading_deg)
        yaw_acc = self.kp_yaw * yaw_err - self.kd_yaw * self.yaw_rate_dps
        self.yaw_rate_dps += yaw_acc * dt
        self.yaw_rate_dps = float(np.clip(self.yaw_rate_dps,
                                          -self.max_yaw_rate, self.max_yaw_rate))
        self.heading_deg = self._wrap_deg(self.heading_deg + self.yaw_rate_dps * dt)

        tilt_deg = min(60.0, float(np.hypot(acc[0], acc[1]) * 6.0))
        vh = float(np.hypot(self.vel[0], self.vel[1]))
        vz = float(self.vel[2])

        # Power model: Ingenuity-class
        #   Hover:  ~350 W (high RPM in thin atmosphere)
        #   Climb:  +60 W per m/s vertical
        #   Cruise: +25 W per m/s horizontal
        #   Tilt:   +8 W per degree (maneuver cost)
        #   Cold:   +80 W heater below threshold
        hover_base_W = 350.0 if self.armed else 0.0
        power_W = hover_base_W + 60.0 * abs(vz) + 25.0 * vh + 8.0 * tilt_deg
        if self.temp_C < COLD_PENALTY_BELOW:
            power_W += 80.0
        self.E_used_J += power_W * dt

        # Thermal: self-heating from electronics + Newtonian cooling
        # Mars atmosphere provides very little convective cooling
        self.temp_C += (0.003 * power_W - 0.03 * (self.temp_C - self.ambient_C)) * dt

        self.t += dt
        self.trace.append({
            "t": round(self.t, 4),
            "x": float(self.pos[0]), "y": float(self.pos[1]), "z": float(self.pos[2]),
            "vx": float(self.vel[0]), "vy": float(self.vel[1]), "vz": float(self.vel[2]),
            "vh": vh,
            "tilt": tilt_deg,
            "heading": float(self.heading_deg),
            "wind_x": float(wind[0]), "wind_y": float(wind[1]), "wind_z": float(wind[2]),
            "power_W": float(power_W),
            "E_used_J": float(self.E_used_J),
            "E_remaining_J": float(self._energy_remaining_J()),
            "battery_soc": round(self._battery_soc(), 4),
            "temp_C": float(self.temp_C),
            "armed": bool(self.armed),
            "battery_dead": bool(self.battery_dead),
        })

    def _run_for(self, duration_s):
        steps = int(math.ceil(duration_s / self.dt))
        for _ in range(steps):
            self._step_physics(self.dt)

    # ── sequence runner ──

    def run_sequence(self, sequence):
        errors = validate_sequence(sequence)
        if errors:
            raise ValueError("Invalid sequence:\n  " + "\n  ".join(errors))
        self.reset()
        for step in sequence:
            action = step["action"]
            until = step.get("until", "none")
            timeout_s = float(step.get("timeout_s", 10.0))
            params = step.get("params", {})

            if action == "env_setup":
                self.ambient_C = float(params.get("temp_C", params.get("temp", -60.0)))
                self.temp_C = self.ambient_C
                self._run_for(min(0.1, timeout_s))
            elif action == "set_wind":
                self.wind = np.array(params, dtype=float)
                self._wind_ramp = None
                self._gust = None
                self._run_for(min(0.1, timeout_s))
            elif action == "ramp_wind":
                dur = float(params["duration_s"])
                self._wind_ramp = {"start": params["start"], "end": params["end"],
                                   "t0": self.t, "dur": dur}
                self._run_for(min(timeout_s, dur + 0.2))
            elif action == "inject_gust":
                total = float(params["rise_s"] + params["hold_s"] + params["fall_s"])
                self._gust = {"delta": params["delta"], "t0": self.t,
                              "rise": float(params["rise_s"]),
                              "hold": float(params["hold_s"]),
                              "fall": float(params["fall_s"])}
                self._run_for(min(timeout_s, total + 0.2))
            elif action == "set_battery_state":
                self.usable_energy_fraction = float(params["usable_energy_fraction"])
                self._run_for(min(0.1, timeout_s))
            elif action == "arm":
                self.armed = True
                self._run_for(min(0.2, timeout_s))
            elif action == "disarm":
                self.armed = False
                self._run_for(min(0.2, timeout_s))
            elif action == "takeoff":
                self.armed = True
                self.target_pos = np.array(
                    [self.pos[0], self.pos[1], float(params["z_m"])], dtype=float)
                if "heading_deg" in params:
                    self.target_heading_deg = float(params["heading_deg"])
                self._wait_until(until, timeout_s)
            elif action == "waypoint":
                self.armed = True
                self.target_pos = np.array(
                    [float(params["x_m"]), float(params["y_m"]),
                     float(params["z_m"])], dtype=float)
                if "heading_deg" in params:
                    self.target_heading_deg = float(params["heading_deg"])
                self._wait_until(until, timeout_s)
            elif action == "hold":
                self.armed = True
                if all(k in params for k in ("x_m", "y_m", "z_m")):
                    self.target_pos = np.array(
                        [float(params["x_m"]), float(params["y_m"]),
                         float(params["z_m"])], dtype=float)
                if "heading_deg" in params:
                    self.target_heading_deg = float(params["heading_deg"])
                hold_dur = float(params.get("duration_s", timeout_s))
                self._run_for(hold_dur)
            elif action == "land":
                self.target_pos = np.array([self.pos[0], self.pos[1], 0.0], dtype=float)
                self._wait_until_land(until, timeout_s)

        return pd.DataFrame(self.trace)

    def _wait_until(self, until, timeout_s):
        settle_accum = 0.0
        t_end = self.t + timeout_s
        while self.t < t_end:
            self._step_physics(self.dt)
            if self.battery_dead:
                break
            if until == "settled":
                if self._settled_condition():
                    settle_accum += self.dt
                    if settle_accum >= self.settle_time_required:
                        break
                else:
                    settle_accum = 0.0
            elif until == "in_transit":
                if float(np.hypot(self.vel[0], self.vel[1])) > 1.0:
                    break

    def _wait_until_land(self, until, timeout_s):
        settle_accum = 0.0
        t_end = self.t + timeout_s
        while self.t < t_end:
            self._step_physics(self.dt)
            if until in ("disarmed", "settled"):
                if self.pos[2] <= 0.05 and float(np.linalg.norm(self.vel)) <= 0.25:
                    settle_accum += self.dt
                    if settle_accum >= self.settle_time_required:
                        self.armed = False
                        break
                else:
                    settle_accum = 0.0
        if until == "disarmed":
            self.armed = False
            self._run_for(0.2)