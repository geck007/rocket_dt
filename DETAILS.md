# rocket_dt details

## Rocket

| | |
|---|---|
| Length / diameter | 1.975 m / 130 mm |
| Liftoff mass | 18.26 kg (dry airframe 9.86 kg, motor hardware 6.60 kg, propellant 1.80 kg) |
| Motor | L1926: 4103 Ns, 2.1 s burn |
| Canards | 4 × airfoil, 64 mm span, CP at station 0.80 m; hinge line at the planform centroid; one servo each |
| Tail fins | 4 × airfoil, 160 mm span, on the free fin can (1.83 kg, roll inertia 0.026 kg m²) |
| Static margin | 1.84 cal at liftoff, 1.8–2.2 cal during the ascent |
| Avionics | 2 IMUs (LSM6DSM, BMI088), 2 barometers (LPS22HH, MS5607), no GNSS (`pad_hold.yaml` adds a hypothetical receiver) |

Baseline flight (vertical rail, 2 m/s wind, no controller): apogee 1793 m at 19.2 s, max speed 209 m/s
(Mach 0.62), max acceleration 11.7 g, rail exit at 14.2 m/s. Uncontrolled, the rocket turns into the wind and
is 45° off vertical at apogee (39° with ideal servos; with zero command, a canard resting against its
backlash is enough to steer it). With `vertical_hold` it stays within about 7° on a 5° rail in 4 m/s wind
while the canards have authority, and tips to ≈ 11° in the last seconds before apogee.

## Dashboard

`streamlit run dashboard/app.py`. Figure builders are in `rocket_dt/viz.py`.

* **Sidebar:** base config, then overrides for:
  * launch, wind/turbulence, fin can and bearing, canard vortices, disturbances
  * sensors on/off, servo parameters
  * controller and its parameters, or an open-loop canard schedule
  * integrator settings, including time on the pad

  Each edit is a listed YAML override, checked like the command-line tools. Runs are kept in a history
  (*Show run*).
* **Graphs:** each is its own chart with a fullscreen button at its top right. Drag to zoom, double-click to reset.
* **Launch:** animated 3D flight; close-up of attitude, relative wind and fin-can rotation; event table.
* **Telemetry:** groups of time histories:
  * controller, trajectory, aerodynamics, attitude, roll & fin can
  * forces, mass, environment, sensors & servos

  Graph selection per group, graphs per row, time window, cursor and full state at the cursor. The
  *Controller* group plots the controller's `telemetry()` and its estimates against the truth. Full-rate
  sensor logs download as CSV. *Tilt of axis from vertical* (Trajectory and Attitude groups) is the angle
  between the rocket's axis and the local vertical, split into East and North (`zenith_angle`, `tilt_east`,
  `tilt_north`).
* **Explorer:** any logged variable against any other, separate or overlaid, across runs; CSV download.
* **Trajectory:** ground track, altitude vs downrange.
* **Vehicle & model:** side view with CG and CP; CP, CN_α and drag vs Mach; canard vortex coupling; build log
  and effective config.
* **Monte Carlo:** runs the config's dispersions; end points, apogee and roll histograms, max tilt,
  input→output sensitivity plots, CSV.
* **OpenRocket:** overlays and coefficient comparison with an OpenRocket CSV export in `data/`.

## Example controller: `vertical_hold`

`rocket_dt/controllers/vertical_hold.py` and `estimation.py`, about 200 lines together. Run with
`configs/vertical_hold.yaml`.

### Workings

Estimator (`controllers/estimation.py`):
* averages the IMU on the pad for gyro bias and the direction of gravity (initial tilt); the magnitude must
  be the launch site's gravity, which gives the accelerometer bias along the vertical (removed in flight)
* detects launch at more than 3 g for five consecutive samples
* integrates the gyro for attitude and the accelerometer for velocity; air density from one barometer
* uses one IMU (`imu`, default `imu0`) and one barometer (`baro`, default `baro0`), falling back to the
  first enabled one

Controller:
* tilt error e = b × up, with b the estimated body axis
* each canard pair: PID on that error, kp·e + ki·∫e in the ground frame, minus (kd/V)·(pitch and yaw rate)
* roll damping −k_roll·p/V
* active from 15 m/s estimated speed (off the rail) until apogee

### Results

`vertical_hold.yaml`: 5° rail, 4 m/s wind.

| | No controller | `vertical_hold` |
|---|---|---|
| Max tilt from vertical while airspeed > 20 m/s | 88° | 7.0° |
| Max tilt from vertical to apogee | 88° | 11° |
| Off the pad's vertical at apogee | 506 m | 30 m (154 m on `imu1`) |
| Apogee | 1747 m | 1794 m |

* **Tilt:** 7.7° above 20 m/s with no canard body carry-over, and 6.5° with all of it. The canards switch
  off when the estimated speed drops below 15 m/s, ≈ 1.5 s before apogee, and the rocket tips further in that
  time. Angle of attack just off the rail is higher (≈ 11°), since the rocket is held vertical instead of
  turning into the wind.
* **Distance:** set mostly by the estimator's attitude error, so it depends on each IMU's turn-on errors.
  The same flight ends 30 m off on `imu0` and 154 m off on `imu1`.

### Limitations

* Estimator accuracy: the estimated axis is 3.2° rms (max 6.9°) off the true one at apogee, over 16 sensor
  seeds. The controller holds its estimate vertical.
  * Pad levelling can't separate the accelerometer's horizontal bias (LSM6DSM 40 mg ≈ 2.3°) or misalignment
    (0.5°) from tilt. The bias along the vertical is calibrated (the pad reading must equal local g).
  * Gyro g-sensitivity (0.05 °/s per g × ≈ 10 g for the 2.1 s boost) adds ≈ 1°.
  * No aiding after launch (barometer altitude and vertical speed).
* Roll is damped, not held at an angle.
* The target is a fixed direction; following a path f(x, y, z) = 0 needs position feedback on top
  (`pad_hold` below does that for the pad's vertical).

## Example controller: `pad_hold`

`rocket_dt/controllers/pad_hold.py`, run with `configs/pad_hold.yaml`. It keeps the rocket over the pad: it
minimises the horizontal distance from the vertical through the pad (the ENU origin). It subclasses
`vertical_hold` and replaces the fixed target with a moving one (`target_direction()`); the attitude loop is
unchanged.

### Workings

Guidance, with r and v the estimated horizontal position and velocity:
* desired horizontal velocity v_des = −r/τ (τ = 2 s)
* target tilt a = (v_des + k_v·(v_des − v))/V (k_v = 3), limited to 10° from vertical
* the axis is pointed along (a_e, a_n, 1). In the boost the thrust follows the axis; in the coast the lift
  acts towards the side the nose points.

Navigation: `estimation.py` with GNSS aiding. The flight hardware has no receiver; `pad_hold.yaml` adds a
hypothetical one (`sensors.gnss`) to show the guidance working.
* **Why GNSS:** the IMU alone ends up tens of metres off by apogee, as much as the drift being removed. The
  attitude estimate is ≈ 3° off (pad levelling, gyro g-sensitivity in the 11 g boost), which tilts the
  integrated thrust. With an ideal IMU the inertial estimate would be good enough.
* **Origin:** the mean GNSS position on the pad (removes the receiver's slowly varying offset).
* **Correction:** each fix is compared with the inertial state at the fix's own time (0.1 s receiver
  latency); 30 % of the position and 50 % of the velocity difference are added.
* **Gap:** the receiver loses lock above 4 g and reacquires 1 s after; the boost is inertial only.
* **Heading:** GNSS is in true ENU, so the estimated heading has to be true. It is set at launch from the
  rail: the lean measured on the pad has to point along the rail azimuth. The rail's tilt and azimuth are
  params (`rail_tilt_deg`, `rail_azimuth_deg`), i.e. what the team measured at the pad; the true rail is
  `launch.*`. Heading error over 32 sensor seeds: 25° rms (max 56°) on a 5° rail, 50° rms (max 164°) on a
  3° rail, 14° rms (max 35°) on a 10° rail. The error is about the lean error over the rail tilt, and the
  LSM6DSM's 40 mg bias is most of the lean error.
* **Fallback:** without GNSS (the flight hardware), or on a rail tilted less than `min_align_tilt_deg` (4°),
  the target is vertical, i.e. `vertical_hold`. Steering on the inertial position alone was tried over 16
  dispersed flights: it ended about as far off (97 m vs 116 m mean, max 191 m vs 219 m) with nearly twice the
  tilt (20° vs 12° mean, max 46° vs 30°).

### Results

`pad_hold.yaml`: same scenario as `vertical_hold.yaml` (5° rail, 4 m/s wind), with the hypothetical GNSS
receiver.

| | `vertical_hold` | `pad_hold` |
|---|---|---|
| Off the pad's vertical at apogee | 30 m | 4.0 m |
| Max off the vertical before apogee | 31 m | 18 m |
| Max tilt from vertical to apogee | 11° | 21° |
| Apogee | 1794 m | 1782 m |
| Same, 8 m/s wind: off at apogee / max tilt | 60 m / 13° | 7.0 m / 34° |
| Monte Carlo, 64 runs, rail 5° ± 0.5°, azimuth ± 3°: off at apogee, mean (max) | 113 m (317 m) | 13.6 m (317 m), median 2.6 m |
| Same Monte Carlo: max tilt to apogee, mean (max) | 12.8° (40°) | 16.7° (56°) |

* **Tilt:** holding position in wind means flying into it, so the axis leans upwind. The lean is largest
  near apogee, where the speed is low and the relative wind is mostly the wind. The 10° limit is on the
  target; the axis exceeds it there, as the canards lose authority.
* **Largest distance:** mid-flight, after the boost (no fix above 4 g and for 1 s after), before the GNSS
  fixes have pulled the estimate in.
* **Heading failures:** 4 of the 64 Monte Carlo runs end 62–317 m off. Their heading errors at launch were
  50°, 50°, −83° and 135°; a typical run's is ≈ 16°. The guidance steers in a frame rotated by the heading
  error, and beyond 90° it steers away from the pad. The LSM6DSM's 40 mg bias makes the rail alignment poor
  on a 5° rail (25° rms).

### Limitations

* Needs GNSS (not on the flight hardware) and a rail tilted at least ~4° (heading). Even then the heading
  from the rail fails in ≈ 6 % of the Monte Carlo runs. A magnetometer, or a heading state in a Kalman filter
  (GNSS velocity against the inertial velocity after reacquisition), would remove the rail requirement and
  most of the heading error.
* The attitude is not corrected by GNSS, only position and velocity.
* The guidance is linear and tuned by hand; it doesn't plan for the falling canard authority near apogee.

## Configuration

| Quantity | Source | Notes |
|---|---|---|
| Airframe geometry, materials, mass components, fin sets, motor-mount position | `.ork` | Changes in the .ork, or in `rocket.overrides` (each needs a `note` and is logged) |
| Thrust(t), per-grain propellant mass(t) | openMotor CSV | |
| Grain geometry and order | openMotor `.ric` | Cross-checked against the CSV grain masses |
| Loaded motor mass, case diameter/length | `.eng` header | `.eng` thrust and propellant mass are only cross-checked |
| Launch site, wind, atmosphere, disturbances, integrator | YAML | Simulation settings in the .ork are ignored |
| Canard vortex model, canard body carry-over, body crossflow C_d | YAML `aero.canard_vortex`, `aero.canard_body_carryover`, `aero.body_crossflow_cd` | |
| Canard servos and hinge line | YAML `actuators.canards` | |
| Sensors | YAML `sensors` | Each has `enabled`; datasheet values below; no GNSS in the baseline |
| Controller | YAML `controller` (`type`, `rate_hz`, `params`) | Types found automatically in `rocket_dt/controllers/` |
| Monte Carlo spreads | YAML `montecarlo.dispersions` | Each run also gets new turbulence and sensor-error seeds; `montecarlo.processes` sets the number of parallel runs (default: one per core) |

### Flight sensors

From the manufacturers' datasheets at 25 °C (the values in `configs/baseline.yaml`). A typical value is used
as 1σ, a maximum as 2σ.

| | `imu0`: ST LSM6DSM | `imu1`: Bosch BMI088 |
|---|---|---|
| Range | ±16 g (its largest; the boost peaks at 11.7 g), ±2000 °/s | ±24 g, ±2000 °/s |
| Noise density | 130 µg/√Hz (at ±16 g), 3.8 m°/s/√Hz | 160 (x, y) / 190 (z) µg/√Hz, 14 m°/s/√Hz |
| Turn-on bias | 40 mg, 2 °/s | 20 mg, 1 °/s |
| Scale factor | ±1 % | gyro ±1 %; accel not given (1 % assumed) |
| Cross-axis / alignment | not given (0.5° assumed) | accel 0.5 %, gyro ±1 %; package alignment 0.5° |
| Gyro g-sensitivity | not given (assumed as BMI088) | 0.1 °/s/g max |
| Output data rate | up to 6.6 kHz | accel up to 1.6 kHz, gyro up to 2 kHz |

The simulation's 2 ms step caps both at 500 Hz.

| | `baro0`: ST LPS22HH | `baro1`: TE MS5607-02BA03 |
|---|---|---|
| Mode | low-noise, low-pass filter at ODR/20, 75 Hz | OSR 4096, 50 Hz (2 × 8.2 ms conversions) |
| Noise | 0.65 Pa RMS | 2.4 Pa RMS |
| Bias | ±0.5 hPa absolute, ±0.5 hPa soldering drift (σ 70 Pa) | ±1.5 hPa at 25 °C (σ 150 Pa) |
| Resolution | 0.024 Pa (4096 LSB/hPa) | 1 Pa (0.01 mbar output) |
| Lag / latency | 0.06 s (bay 0.02 s + filter 0.04 s) | 0.02 s (bay), result 12 ms after sampling |
| Range | 260–1260 hPa | 10–2000 hPa (full accuracy 300–1100) |
| Temperature | ±1.5 °C | ±0.8 °C |

Pressure bias doesn't matter for altitude above the pad (it cancels). It matters for the air density, by
about 0.1 %.

The config is strict: unknown keys, missing required keys, unknown override fields, unknown controller
parameters, ambiguous component paths and disagreeing motor files raise errors. Child configs use
`extends: baseline.yaml` and list only what differs. `Transition#1` / `Transition#2` address siblings
with the same name.

## Model

* **Frames:** inertial ENU with origin at the pad. Body frame: origin at the nose tip, +x forward; OpenRocket
  station X is body x = −X. Attitude is a unit quaternion (body → ENU).
* **State:** CG position and velocity, quaternion, body rates, fin-can roll angle and rate relative to the
  body. Fixed-step RK4 (2 ms); canard deflections and turbulence held constant within a step.
* **Fin can:** axisymmetric rotor on a bearing. Its spin enters the rigid-body equations (gyroscopic
  coupling); only bearing friction couples its roll to the body (Coulomb + viscous, smoothed with tanh).
  `fin_can.enabled: false` locks it.
* **Aerodynamics** (`aero.py`): extended Barrowman as implemented in OpenRocket (Niskanen 2009), evaluated
  with the local flow at every lifting element, so pitch and roll damping come from the lift model.
  * Nose and transitions: slender-body CNα, Jorgensen's form for large α.
  * Body crossflow lift η·C_dc·A_plan·sin²α (Jorgensen) over 2.5 cm slices: C_dc = 1.2 (subcritical
    cylinder, `aero.body_crossflow_cd`), η = 0.72 for L/D = 15. OpenRocket's K = 1.1 overstates the
    broadside force by ≈ 25 %.
  * Fins and canards: per-fin Diederich lift slope in spanwise strips, plus a flat-plate crossflow term
    (C_dc 1.2) at high α. Both use the dynamic pressure of the flow in the fin's chordwise plane; the
    interference factors below act on the attached-flow lift only, and lift fades as cos α so a broadside
    fin carries crossflow only. Lift at the MAC quarter chord (three-quarter chord in reverse flow),
    crossflow at mid-chord.
  * Fin interference (`interference.py`):
    * Body angle of attack: Barrowman's K_T = 1 + r/(s+r), as in OpenRocket.
    * Fin deflections (canard commands, cant, misalignment) and roll rate: slender-body factors computed at
      build time for each fin set's r/s and fin count. Canards: own load 0.90 (K_T would give 1.48), all
      four in roll 0.70, a pitch pair 0.94 plus 0.50 carried by the body, roll damping 0.71.
    * Body carry-over of a deflected canard scaled by `aero.canard_body_carryover` (hinge gap at the root).
  * Drag: skin friction with a roughness limit, pressure drag, fin edge drag by cross-section, base drag,
    OpenRocket's axial-force-vs-α multiplier (zero at 90°). Tail-first, the build-up is redone for the
    reversed body (base facing the flow): CD 0.94 against 0.39 nose-first.
  * Canard vortices (`aero.canard_vortex`): one tip vortex per canard, strength from that canard's lift plus
    its body carry-over. The vortex and its image in the body are carried to the tail fins (roll lag,
    crossflow drift, Lamb–Oseen core) and change every fin strip's angle of attack. Resolved per
    canard–fin pair, dependent on fin-can angle, including the downwash `static_cp` reports.
  * Canard hinge moments: each strip's force at its local quarter chord, about the hinge line.
  * Subsonic only (to about Mach 0.8).
* **Mass** (`mass.py`): every component is a mass element with a full inertia tensor. Motor: case hardware
  plus four burning grains following openMotor. Jet damping and the dI/dt term included.
* **Environment:**
  * ISA atmosphere (optional temperature offset), latitude-dependent gravity
  * constant or power-law wind, optional Dryden-type turbulence
* **Disturbances** (build errors; all zero is a perfect rocket):
  * thrust misalignment and offset, thrust and drag scale
  * misalignment of each fin; for the canards this is the canard zero offset
  * CG offset (`cg_offset_mm`): the vehicle's lateral CG offset at liftoff. The off-axis mass is put in the
    airframe (without motor and fin can) and the motor stays on the axis, so the offset grows as m(0)/m(t)
    during the burn (≈ +10 %). Thrust, drag and the aerodynamic forces act about the offset CG, and the
    sensors' lever arms use it.
  * airframe principal-axis tilt (`inertia_axis_tilt_deg`): products of inertia. Negligible while the body
    roll stays slow.
  * nose cone misalignment (`nose_misalignment_deg`): the nose takes its angle of attack about its own axis,
    so it lifts at zero body angle of attack (CN = 2·δ at the nose CP for small angles).
  * fin can imbalance: CG off the bearing axis (`fincan_cg_offset_mm`, static) and principal axis tilted
    from it (`fincan_axis_tilt_deg`, couple). Both act as a product of inertia P that turns with the fin
    can, P = (1 − m_f/m)·L·m_f·e + (I_t − I_x)·τ, giving a moment Ω²·(e_x × P) on the vehicle at the
    fin can's spin rate Ω. The CG wobbles by m_f·e/m, and the IMUs feel the airframe's vibration
    Ω²·m_f·e/m. The Ω′ term and the gyroscopic coupling with the slow body rates are neglected.
* **Canard servos** (`actuators.py`): `ideal` or `servo`. The servo is a second-order position loop (natural
  frequency, damping, holding stiffness) with stall torque, torque–speed rate limit, deadband, command
  quantisation, backlash and end stops, loaded by the hinge moment.
* **Sensors** (`sensors.py`): own rate, latency, mounting position, `enabled` switch and random stream (from
  `sensors.seed`).
  * IMU: specific force at the sensor point (lever-arm terms), turn-on bias, bias drift, noise, scale factor,
    misalignment, gyro g-sensitivity, saturation, quantisation.
  * Barometers: ISA pressure at the sensor, static-port error ∝ q, port lag, bias, noise, quantisation.
  * GNSS (not on the flight hardware): ENU position and velocity with a slowly varying error, loss of lock
    above 4 g, re-acquisition after 1 s.
* **Pad phase:** for `simulation.pad_time_s` before ignition the rocket sits on the rail with sensors,
  controller and servos running.

## Validation

`configs/validation_openrocket.yaml` vs `data/all.csv`. `all.csv` is from an older revision of the design
(`yay it works.rkt`). The validation config rebuilds that revision from the current .ork with five logged
overrides, locks the fin can and switches off the canard vortices (neither is modelled by OpenRocket).

| | rocket_dt | OpenRocket |
|---|---|---|
| Apogee | 1925.9 m | 1931.0 m (−0.26 %) |
| Time to apogee | 19.69 s | 19.74 s |
| Max speed | 223.5 m/s | 223.9 m/s |
| Liftoff mass / CG | 17.152 kg / 1.2400 m | 17.150 kg / 1.2406 m |
| CD at OpenRocket's (M, Re) | +0.002 mean diff | 0.42 |
| CP (small α) | +0.4 cm mean diff | |

Component masses agree to better than 0.001 %. Known differences:
* Roll inertia (+16 %): OpenRocket models the motor as a solid cylinder.
* Damping: OpenRocket's empirical damping terms give a less damped angle-of-attack oscillation.
* Descent: OpenRocket clips fin lift at 20° and falls tail-first; this model turns nose-down ≈ 3 s after apogee.

## Placeholders

| Item | Current value | Source for a measured value |
|---|---|---|
| Fin-can roll inertia | 0.026 kg m² (upper-bound estimate) | CAD: fin can → Properties |
| Bearing friction (61820) | 0.02 N m Coulomb, 1e-4 N m s viscous | spin-down test of the built fin can |
| Grain position in case, case hardware CG | stack centred, no gaps; case centre | motor drawing |
| Canard servo dynamics | Waveshare ST3215: 2.94 N m stall, 270 °/s, 0.088° resolution are from its datasheet (12 V). Placeholders: 15 Hz, ζ 0.7, 40 N m/rad holding stiffness, deadband 0.1°, backlash 0.2° | bench tests: small-step response, torque vs deflection, play at the canard |
| Canard hinge line | planform centroid (54 mm aft of the root LE) | actual hinge position |
| IMU mounting misalignment, LSM6DSM g-sensitivity and accel scale factor | assumed (not in the datasheets): 0.5°, 0.05 °/s/g, 1 % | bench calibration (tumble test) |
| IMU and barometer positions | both IMUs at station 1.015 m, barometers at 1.02 m | avionics bay drawing |
| Barometer static-port error | 0 | fit from flight data (depends on the vent holes) |
| Canard vortex strength / core radius | factor 1.0 / 6 mm (dispersed 0.5–1.5 in Monte Carlo) | CFD, or fin-can spin under a known canard offset in flight |
| Canard body carry-over | 0.5 of the slender-body value (dispersed 0–1 in Monte Carlo) | hinge gap; wind tunnel or pitch response to a canard step in flight |
| Body crossflow drag coefficient | 1.2 (subcritical cylinder) | only matters at high α; descent is insensitive to it |
| `vertical_hold` gains | kp 5, ki 2.5, kd 75 m, k_roll 0.76 m | tuning against measured servo and sensors |
| `pad_hold` guidance and GNSS gains | τ 2 s, k_v 3, GNSS 0.3 / 0.5 | tuning; GNSS gains against the real receiver's noise |

## Findings

* Static margin 1.8–2.2 cal during the ascent; canard downwash on the tail costs ≈ 0.14 cal.
* Roll authority is high with a free fin can. The tail fins' roll damping acts on the fin can, which spins
  on its bearing; only the bearing friction passes any of it to the body. So the body's roll is damped only by
  the canards' own roll damping, and 0.1° of canard misalignment gives ≈ 150 °/s of body roll, and 5° gives
  ≈ 9,000 °/s. Servo resolution, backlash
  and canard zero offset have a large effect.
* The hinge moment pushes the canards away from neutral (canard CP 16 mm ahead of a centroid hinge).
  * A 0.5° command becomes ≈ 0.7° in flight: quantisation to 0.53°, half the backlash, servo compliance.
  * With zero command, angle-of-attack loads hold the canards at ≈ ±0.17° inside the backlash.
  * A hinge about 38 mm aft of the root LE (at the CP) would remove most of the load.
* Canard vortices reverse the roll on the tail.
  * Induced torque on the fin can: −0.87× the canard roll moment with fins in line with the canards,
    −1.35× with the vortices midway between fins.
  * The free fin can absorbs this and is kicked the opposite way during canard transients; the body's roll
    response is unchanged.
  * One vortex per canard, strength from an impulse balance (lift plus body carry-over). Slender-body theory
    puts the circulation shed at the root within ≈ 20 % of it.
* Without recovery events the descent is ballistic. The rocket hangs broadside for ≈ 2.5–3.5 s after apogee
  (≈ 12 m/s), then turns nose-down and hits the ground at ≈ 157 m/s ≈ 40 s after launch. Broadside, the CP is
  0–0.3 cal aft of the CG (depending on fin-can roll angle), so this phase is marginally stable; it barely
  changes over body crossflow C_dc 0.4–1.8. Not modelled: wake shielding of the leeward fins, drag crisis of
  the body (crossflow above ≈ 35 m/s).
* **Build errors** (measured on the baseline):
  * 1 mm CG offset: max tilt to apogee 45° → 55° without control (baseline), and 11° → 13° with
    `vertical_hold` (`vertical_hold.yaml`). With `vertical_hold` the extra tilt comes at apogee, where canard
    authority runs out; above 20 m/s it stays at 7°. The body roll rises from 11 °/s to 40 °/s.
  * 0.3° nose misalignment: 45° → 65° without control, 11° → 12° with `vertical_hold`.
  * 0.3° airframe principal-axis tilt: no visible effect.
  * Fin can imbalance needs the fin can to spin. In `fincan_disturbance_demo.yaml` it reaches only ≈ 1 Hz,
    where 0.5 mm of static imbalance gives < 0.01 N m. The moment grows with Ω²: it would matter at tens of
    Hz. The body roll and fin can spin stay 2.5–5× below the pitch natural frequency (0.3–2.5 Hz), so
    there is no roll resonance there.

### Roll damping

Niskanen's roll-damping moment for a set of N fins (strip theory with the 2-D aerofoil slope) is
M = −(q̄/V)·N·C_Nα0·Σc_i·ξ_i²·Δξ_i·p, with C_Nα0 = 2π/β. The geometry sum and C_Nα0 are airframe constants
(`sum_c_xi2_dxi`, `sum_c_xi2_dxi_can`, `CNa0`). The simulation uses the same strip model with two corrections:
the fin's finite-span (Diederich) lift slope instead of 2π/β, and the slender-body roll-damping factor for the
fins on the body (`interference.py`, checked against the conformal-map solution).

| | 3-D / 2-D slope (M 0.3) | × body and fin interference | = simulation / Niskanen |
|---|---|---|---|
| Tail fins (fin can) | 0.40 | 0.57 | 0.23 (0.20 at M 0.6) |
| Canards (body) | 0.38 | 0.71 | 0.27 (0.24 at M 0.6) |

Tail fins at 100 m/s: 0.195 N m s/rad in the simulation, 0.857 from Niskanen's formula.

* **Which is better:** the 2-D slope treats every strip as part of an infinite wing, so Niskanen's value is an
  upper bound (no tip losses, no body). Tip losses are large on fins this short (aspect ratio ≈ 2 per pair),
  and larger for rolling than for uniform angle of attack, because the loading is opposite on each side. The
  simulation's value is the better estimate, but it isn't exact: the slender-body factor is exact only for
  very short fins, the Diederich slope is for uniform angle of attack, and viscous losses and the fin-can gap
  are left out.
* **Measuring it:** spin the fin can in a 25–30 m/s airflow (car roof or wind tunnel), release it and log
  the spin rate (Hall sensor). The decay time constant is I/damping (I = 0.026 kg m²), after subtracting the
  bearing friction from a spin-down in still air. At 30 m/s the simulation predicts ≈ 0.45 s and Niskanen's
  formula ≈ 0.10 s.

### Canard overtravel

A controller's clip (`max_deflection_deg`, 10° in the examples) limits the command, not the canard. The
canard can go past it because the hinge line (planform centroid, 54 mm aft of the root LE) is 16 mm aft of
the canard's CP (MAC quarter chord, 38 mm), so the hinge moment pushes the canard away from neutral.

| Speed | 100 m/s | 150 m/s | 200 m/s | 230 m/s |
|---|---|---|---|---|
| Hinge moment at 10°, zero angle of attack | 0.16 N m | 0.37 N m | 0.67 N m | 0.91 N m |

In flight, with angle of attack, it reaches ≈ 1.2 N m.

* **Static:** the servo gives under the load, δ ≈ command + H/K + half the backlash and deadband. With the
  placeholder stiffness K = 40 N m/rad, a 10° command holds at ≈ 11.2–12.3° at 200 m/s and above.
* **Dynamic:** after a large command step the servo slews at its rate limit and brakes with its stall torque
  minus the hinge moment, so it overshoots. With the old placeholder servo (1.5 N m) this drove the canards to
  the 15° limit:

| ±10° square-wave command, servo alone, hinge stiffness 5.3 N m/rad (≈ 230 m/s) | Peak deflection |
|---|---|
| Old placeholder servo: 1.5 N m stall, 500 °/s | 15.1° (at the stop, plus half the backlash) |
| Waveshare ST3215: 2.94 N m stall, 270 °/s | 9.4–10.9° (period 20–200 ms); 11.6° at 7 N m/rad |

  With the old placeholder and 7 N m/rad, even a steady 10° command ran away to the stop, because the hinge
  moment exceeded the stall torque. The ST3215 holds it at 12.3°.
* **The ST3215 has no mechanical stop.** The model still stops the canard at `limit_deg` (15°). With the
  ST3215's torque the canard doesn't reach it in these cases.
* **Keeping the canard within 10°:** move the hinge to ≈ 38 mm from the root LE (most of the load goes away),
  clip the command lower, or rate-limit it. A command that switches between the limits every step is a
  controller problem in any case.

## Open items

* Estimator aiding with the barometers; levelling with the known rail angle.
* Guidance along a path f(x, y, z) = 0 (vertical line, or a rail tilted up to ≈ 5°); roll-angle hold.
* Bench data for the servo and sensors to replace the placeholders.
* Recovery events (drogue/main) for descent and landing dispersion.
* Software in the loop with the real flight software.
