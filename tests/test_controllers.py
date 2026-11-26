"""Controller registry, pad phase, strapdown estimator and the vertical_hold example."""

import copy
import math

import numpy as np
import pytest

from rocket_dt import quaternion as Q
from rocket_dt.atmosphere import G0
from rocket_dt.builder import build_simulation
from rocket_dt.config import ConfigError, ImuConfig, load_config, load_raw, parse_config
from rocket_dt.controllers import CONTROLLERS, make_controller
from rocket_dt.controllers.estimation import StrapdownEstimator
from rocket_dt.controllers.vertical_hold import VerticalHold
from rocket_dt.sensors import ImuSample

DT = 0.002


def test_controller_config_is_strict(root):
    raw = load_raw(root / "configs/vertical_hold.yaml")
    cfg = parse_config(copy.deepcopy(raw), root / "configs")
    from rocket_dt.builder import build_rocket
    rk = build_rocket(cfg)
    assert isinstance(make_controller(cfg, rk), VerticalHold)
    bad = copy.deepcopy(raw)
    bad["controller"]["params"]["kpp"] = 1.0
    with pytest.raises(ConfigError, match="unknown key"):
        make_controller(parse_config(bad, root / "configs"), rk)
    bad["controller"] = {"type": "autopilot"}
    with pytest.raises(ConfigError, match="not registered"):
        make_controller(parse_config(bad, root / "configs"), rk)


def test_airframe_constants(root):
    raw = load_raw(root / "configs/vertical_hold.yaml")
    from rocket_dt.builder import build_rocket
    rk = build_rocket(parse_config(copy.deepcopy(raw), root / "configs"))
    p = make_controller(parse_config(copy.deepcopy(raw), root / "configs"), rk).p
    assert p.Sref == pytest.approx(rk.aero.ref_area)
    assert p.X_cp == pytest.approx(p.sum_CNaX / p.CNa_tot)
    assert p.sum_CNaX2 > p.sum_CNaX ** 2 / p.CNa_tot  # Cauchy-Schwarz: the arms are not all equal
    assert p.canard_angles_deg == pytest.approx([0.0, 90.0, 180.0, 270.0])
    assert p.mass_wet > p.mass and p.S_cg_wet > p.S_cg and 0.2 < p.CD0 < 1.0
    assert p.X_cp_can < 0.0 < p.X_cp  # canards ahead of the CG, rocket stable without them
    assert p.CNa_can > 0.0 and p.Y_cp_can > rk.aero.ref_length / 2
    # the full model adds the canards' downwash on the tail fins, which lowers the total a little
    cna_full, _ = rk.aero.static_cp(p.model_mach)
    assert 0.85 < cna_full / (p.CNa_tot + p.CNa_can) < 1.0
    dry = rk.mass.at(1e3)
    assert p.mass == pytest.approx(dry.mass) and p.inertia.shape == (3, 3)
    np.testing.assert_allclose(p.inertia, dry.inertia)
    # build errors are unknown to the team: the constants are the nominal rocket's
    disturbed = copy.deepcopy(raw)
    disturbed["disturbances"] = {"cg_offset_mm": [20.0, 0.0], "inertia_axis_tilt_deg": [3.0, 0.0]}
    cfg_d = parse_config(disturbed, root / "configs")
    p_d = make_controller(cfg_d, build_rocket(cfg_d)).p
    assert p_d.S_cg == p.S_cg and p_d.sum_CNaX2 == p.sum_CNaX2
    np.testing.assert_array_equal(p_d.inertia, p.inertia)
    raw["controller"]["params"] |= {"CNa_can": 3.0, "inertia": [[0.05, 0, 0], [0, 6, 0], [0, 0, 6]]}
    p = make_controller(parse_config(copy.deepcopy(raw), root / "configs"), rk).p
    assert p.CNa_can == 3.0 and p.inertia[1, 1] == 6.0  # config values win
    raw["controller"]["params"]["inertia"] = [[1.0, 0.0]]
    with pytest.raises(ConfigError, match="3x3"):
        make_controller(parse_config(raw, root / "configs"), rk)


def _feed(est, n, gyro, accel, t0=0.0):
    for k in range(n):
        est.update_imu(ImuSample(t=t0 + k * DT, accel=np.asarray(accel, float), gyro=np.asarray(gyro, float)))
    return t0 + n * DT


def test_estimator_calibrates_on_the_pad_and_detects_launch():
    est = StrapdownEstimator(ImuConfig(name="imu0", station=1.0))
    tilt = math.radians(5.0)
    f_pad = G0 * np.array([math.cos(tilt), 0.0, math.sin(tilt)])  # rail leaning 5 deg: gravity partly along body z
    bias = np.array([0.01, -0.02, 0.005])
    t = _feed(est, 1000, bias, f_pad, t0=-2.0)
    assert not est.launched
    _feed(est, 10, bias, [60.0, 0.0, 0.0], t0=t)
    assert est.launched and est.calibrated
    assert est.gyro_bias == pytest.approx(bias, abs=1e-12)
    axis = est.R[:, 0]
    assert math.degrees(math.acos(axis[2])) == pytest.approx(5.0, abs=1e-6)


def test_estimator_removes_the_vertical_accel_bias_on_the_pad():
    g_site = 9.792
    est = StrapdownEstimator(ImuConfig(name="imu0", station=1.0), gravity=g_site)
    bias = np.array([-0.9, 0.0, 0.0])  # ~ -90 mg along the body axis
    t = _feed(est, 1000, [0, 0, 0], g_site * np.array([1.0, 0, 0]) + bias, t0=-2.0)
    t = _feed(est, 5, [0, 0, 0], [60.0, 0, 0] + bias, t0=t)
    assert est.launched and est.accel_bias == pytest.approx(bias, abs=1e-9)
    _feed(est, 5000, [0, 0, 0], [g_site + 20.0, 0, 0] + bias, t0=t)  # 10 s at 20 m/s^2 net, straight up
    expected = (60.0 - g_site) * DT + 20.0 * 5000 * DT  # the launch sample, then 10 s at 20 m/s^2
    assert est.velocity[2] == pytest.approx(expected, abs=1e-6)  # no bias drift (it would be 9 m/s)


def test_estimator_integrates_rotation():
    est = StrapdownEstimator(ImuConfig(name="imu0", station=1.0))
    t = _feed(est, 500, [0, 0, 0], [G0, 0, 0], t0=-1.0)
    t = _feed(est, 10, [0, 0, 0], [60.0, 0, 0], t0=t)
    _feed(est, 500, [0.0, math.radians(10.0), 0.0], [60.0, 0, 0], t0=t)  # 10 deg/s pitch for 1 s
    assert math.degrees(math.acos(est.R[2, 0])) == pytest.approx(10.0, abs=0.1)


@pytest.fixture(scope="module")
def vh_sim():
    from pathlib import Path
    return build_simulation(load_config(Path(__file__).resolve().parents[1] / "configs/vertical_hold.yaml"))


def test_vertical_hold_command_turns_the_rocket_back_upright(vh_sim):
    """Signs end to end: for a tilted rocket the commanded canards produce a moment that reduces the tilt."""
    rk, ctrl = vh_sim.rocket, vh_sim.controller
    ctrl.reset()
    est = ctrl.est
    est.launched, est.velocity = True, np.array([0.0, 0.0, 100.0])
    for axis in ([0, 1, 0], [0, 0, 1], [0, 1, 1]):
        est.q = Q.multiply(Q.from_two_vectors(np.array([1.0, 0, 0]), np.array([0, 0, 1.0])),
                           Q.from_axis_angle(axis, math.radians(3.0)))  # nose tipped 3 deg off vertical
        ctrl.integral[:] = 0.0
        from rocket_dt.control import ControllerInput
        from rocket_dt.sensors import SensorReadings
        cmd = ctrl.update(ControllerInput(1.0, SensorReadings(imu={"imu0": []}), None))
        assert ctrl.active and np.abs(cmd).max() > 0
        r = rk.aero.evaluate(np.array([100.0, 0, 0]), np.zeros(3), 0.0, 0.0, cmd, 1.225, 340.3, 1.46e-5,
                             rk.mass.at(1.0).cg_station)
        r0 = rk.aero.evaluate(np.array([100.0, 0, 0]), np.zeros(3), 0.0, 0.0, None, 1.225, 340.3, 1.46e-5,
                              rk.mass.at(1.0).cg_station)
        m_world = est.R @ (r.moment - r0.moment)
        wanted = np.cross(est.R[:, 0], [0, 0, 1.0])  # rotation axis that brings the nose up
        assert m_world @ wanted > 0.9 * np.linalg.norm(m_world) * np.linalg.norm(wanted)


def test_pad_phase_runs_sensors_before_ignition(root):
    cfg = load_config(root / "configs/baseline.yaml")
    cfg.simulation.pad_time_s = 1.0
    cfg.simulation.t_max = 0.5
    sim = build_simulation(cfg)
    res = sim.run()
    imu = res.sensors["imu0"]
    assert imu["t"][0] == pytest.approx(-1.0)
    pad = imu["t"] < 0
    assert np.allclose(imu["true_ax"][pad], sim.g, atol=1e-9)  # at rest on a vertical rail: +1 g along the axis
    assert res.data["t"][0] == 0.0 and res.events["liftoff"] < 0.01


@pytest.mark.slow
def test_vertical_hold_keeps_the_rocket_upright(root):
    out = {}
    for kind in ("none", "vertical_hold"):
        cfg = load_config(root / "configs/vertical_hold.yaml")
        cfg.controller.type = kind
        if kind == "none":
            cfg.controller.params = {}
        r = build_simulation(cfg).run()
        d = r.data
        asc = (d["t"] >= r.events["rail_exit"]) & (d["t"] <= r.events["apogee"])
        fast = asc & (d["airspeed"] > 20.0)  # canards on until the estimated speed drops below min_speed (15 m/s)
        out[kind] = (math.degrees(d["zenith_angle"][fast].max()), math.degrees(d["zenith_angle"][asc].max()), d)
    assert out["none"][0] > 45.0  # 5 deg rail + 4 m/s wind: weathercocks far over without control
    assert out["vertical_hold"][0] < 10.0
    assert out["vertical_hold"][1] < 15.0  # tips a little further in the last seconds, with the canards off
    d = out["vertical_hold"][2]
    assert d["ctrl_active"].max() == 1.0 and d["ctrl_calibrated"][-1] == 1.0
    off = np.where(d["ctrl_active"] > 0)[0][-1]
    assert d["airspeed"][off] == pytest.approx(15.0, abs=3.0)  # estimated speed still right near apogee
    assert np.degrees(np.abs(d["p"]).max()) < 30.0  # roll damped


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(CONTROLLERS))
def test_every_controller_flies_the_first_seconds(root, name):
    """Smoke test for every controller module in rocket_dt/controllers/ (default params, baseline rocket)."""
    cfg = load_config(root / "configs/baseline.yaml")
    cfg.controller.type, cfg.controller.params = name, {}
    cfg.simulation.t_max = 3.0
    sim = build_simulation(cfg)
    n = sim.rocket.aero.n_canards
    update = sim.controller.update

    def checked(inp):
        cmd = np.asarray(update(inp), dtype=float)
        assert cmd.shape == (n,), f"{name} must return one deflection (rad) per canard"
        assert np.all(np.isfinite(cmd)), f"{name} returned a non-finite command"
        return cmd

    sim.controller.update = checked
    d = sim.run().data
    assert d["t"][-1] > 2.9
    assert all(np.all(np.isfinite(v)) for k, v in d.items() if k.startswith("ctrl_"))


def _launched_estimator(rail_tilt_deg=5.0, rail_azimuth_deg=90.0, lean_dir_body=(0.0, 1.0), pad_gnss=None, **kw):
    """Estimator calibrated on a rail leaning towards ``lean_dir_body`` (body y, z), then launched."""
    est = StrapdownEstimator(ImuConfig(name="imu0", station=1.0), rail_tilt_deg=rail_tilt_deg,
                             rail_azimuth_deg=rail_azimuth_deg, **kw)
    tilt = math.radians(rail_tilt_deg)
    ly, lz = lean_dir_body
    # body axis leans by `tilt`; gravity's reaction (up) is then partly along body -lean
    f_pad = G0 * np.array([math.cos(tilt), -math.sin(tilt) * ly, -math.sin(tilt) * lz])
    t = _feed(est, 500, [0, 0, 0], f_pad, t0=-1.0)
    if pad_gnss is not None:
        est.update_gnss(pad_gnss)
    _feed(est, 10, [0, 0, 0], [60.0, 0, 0], t0=t)
    return est


@pytest.mark.parametrize("azimuth", [0.0, 90.0, 225.0])
@pytest.mark.parametrize("lean", [(0.0, 1.0), (1.0, 0.0), (-0.6, 0.8)])
def test_estimator_aligns_heading_with_the_rail(azimuth, lean):
    est = _launched_estimator(rail_azimuth_deg=azimuth, lean_dir_body=lean)
    assert est.heading_aligned
    axis = est.R[:, 0]
    a = math.radians(azimuth)
    assert axis[:2] / np.linalg.norm(axis[:2]) == pytest.approx([math.sin(a), math.cos(a)], abs=1e-6)
    assert math.degrees(math.acos(axis[2])) == pytest.approx(5.0, abs=1e-6)


def test_estimator_does_not_align_heading_on_a_near_vertical_rail():
    est = _launched_estimator(rail_tilt_deg=2.0)
    assert not est.heading_aligned


def test_estimator_gnss_correction_uses_the_state_at_the_fix_time():
    from rocket_dt.sensors import GnssSample
    pad = GnssSample(-0.5, True, np.array([1.0, 2.0, 3.0]), np.zeros(3))  # the pad fix is the origin
    est = _launched_estimator(pad_gnss=pad, gnss_gain_pos=0.5, gnss_gain_vel=0.0)
    assert est.launched and est.gnss_fixes == 0
    est.position[:] = 0.0
    est._history.clear()
    t = est._t_last
    for k in range(50):  # coast at 10 m/s east, exactly
        est._history.append((t + k * DT, np.array([10.0 * k * DT, 0, 0]), np.array([10.0, 0, 0])))
    est.position = est._history[-1][1].copy()
    t_fix = est._history[10][0]
    true = np.array([10.0 * 10 * DT + 4.0, 0.0, 0.0])  # the estimate is 4 m short of the fix (at the fix time)
    for _ in range(2):  # the second identical fix only closes half of what's left: no double counting
        est.update_gnss(GnssSample(t_fix, True, true + [1.0, 2.0, 3.0], np.array([10.0, 0.0, 0.0])))
    assert est.position[0] - 10.0 * 49 * DT == pytest.approx(4.0 * 0.75)
    assert est.gnss_fixes == 2


def test_pad_hold_steers_back_over_the_pad_and_falls_back_to_vertical(root):
    from rocket_dt.controllers.pad_hold import PadHold
    cfg = load_config(root / "configs/pad_hold.yaml")
    sim = build_simulation(cfg)
    ctrl = sim.controller
    assert isinstance(ctrl, PadHold) and ctrl.has_gnss
    ctrl.reset()
    ctrl.est.heading_aligned = True
    ctrl.est.velocity = np.array([0.0, 0.0, 100.0])
    ctrl.est.position = np.array([10.0, 0.0, 500.0])  # 10 m east of the pad's vertical
    t = ctrl.target_direction()
    assert t[0] < 0 and abs(t[1]) < 1e-12  # leans west, back towards the axis
    ctrl.est.position[:] = [0.0, 0.0, 500.0]
    ctrl.est.velocity = np.array([0.0, -5.0, 100.0])  # over the pad but drifting south
    assert ctrl.target_direction()[1] > 0
    ctrl.est.heading_aligned = False  # no usable horizontal position: vertical_hold
    assert ctrl.target_direction() == pytest.approx([0.0, 0.0, 1.0])


@pytest.mark.slow
def test_pad_hold_keeps_the_rocket_over_the_pad(root):
    d = build_simulation(load_config(root / "configs/pad_hold.yaml")).run().data
    i = int(np.argmax(d["z"]))
    assert d["ctrl_guiding"][i] == 1.0 and d["ctrl_gnss_fixes"][i] > 100
    assert math.hypot(d["x"][i], d["y"][i]) < 10.0  # vertical_hold: ~95 m in the same scenario
