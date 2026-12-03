"""Restricted Area Entry / Exit (feet in a drawn zone, without flicker), the inside test, and the heartbeat
listing every configured event that is not running."""
from types import SimpleNamespace

import numpy as np
import pytest

from vision.engine.core import draw_boxes
from vision.engine.geometry import point_in_polygon
from vision.engine.handlers import _ZONE_VISITS, EVENT_HANDLERS, FrameCtx, Track, ZoneVisits, unsupported_reason
from vision.engine.health import CloudReporter

@pytest.fixture(autouse=True)
def fresh_zone_state():
    """Stays are kept per camera id across config versions: every test starts from none."""
    _ZONE_VISITS.clear()
    yield
    _ZONE_VISITS.clear()


ZONE = [[0.4, 0.4], [0.8, 0.4], [0.8, 0.9], [0.4, 0.9]]
UPLOAD = {"countIntervalSeconds": 60}
T0 = 1_700_000_000          # 2023-11-14 22:13:20 UTC
FPS = 10


def ev(code, **settings):
    return {"code": code, "kind": "alert" if code.endswith("entry") else "info",
            "settings": {"minConfidence": 0.5, "cooldownSeconds": 60, "zone": ZONE, "schedule": None, **settings}}


def pair(cam=None, **settings):
    cam = cam or {"id": "cam_1", "name": "door"}
    return [EVENT_HANDLERS[c](cam, ev(c, **settings), UPLOAD, "UTC")
            for c in ("restricted_area_entry", "restricted_area_exit")]


def person(tid, fx, fy, conf=0.9, w=0.1, h=0.3):
    """A person whose feet (box bottom-centre) are at (fx, fy)."""
    return Track(tid, "person", conf, (fx - w / 2, fy - h, fx + w / 2, fy), conf, 10)


def replay(handlers, path, start=0.0):
    """path(t) -> list of tracks at second t; runs the handlers at FPS from `start` until path returns None."""
    out, i = [], 0
    while True:
        t = start + i / FPS
        tracks = path(t)
        if tracks is None:
            return out
        ctx = FrameCtx("cam_1", t, T0 + t, 1280, 720, tracks)
        for h in handlers:
            out += [(round(t, 2), r) for r in h.frame(ctx)]
        i += 1


def codes(out):
    return [r.code.rsplit("_", 1)[1] for _, r in out]


# --- inside test --------------------------------------------------------------------------------------------
def test_point_in_polygon_concave_and_edges():
    concave = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.5, 0.5], [0.1, 0.9]]   # a "V" notch from the bottom
    assert point_in_polygon((0.5, 0.3), concave)
    assert not point_in_polygon((0.5, 0.7), concave)                         # inside the notch
    assert point_in_polygon((0.15, 0.8), concave) and point_in_polygon((0.85, 0.8), concave)   # the two legs
    left = [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]
    right = [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]]
    for p in [(0.5, 0.5), (0.5, 0.25), (0.5, 0.99)]:     # on the shared edge: in exactly one of the two
        assert point_in_polygon(p, left) != point_in_polygon(p, right), p
    assert point_in_polygon((0.4, 0.6), ZONE) and not point_in_polygon((0.8, 0.6), ZONE)   # left in, right out


# --- replay with synthetic tracks ---------------------------------------------------------------------------
def test_walk_in_gives_one_entry_with_snapshot_and_zone():
    out = replay(pair(), lambda t: [person(7, 0.2 if t < 1 else 0.6, 0.7)] if t < 6 else None)
    assert codes(out) == ["entry"]
    t, r = out[0]
    assert 1.4 <= t <= 1.6                                  # inside 3 frames and 0.5 s after stepping in at 1.0
    assert r.value is None and r.confidence == 0.9 and r.snapshot and r.zones == [ZONE]
    assert r.details["trackId"] == 7 and r.details["phase"] == "entry" and r.details["zone"] == "restricted"
    assert r.details["enteredAt"] == "2023-11-14T22:13:21.000Z" and r.wall == T0 + 1.0
    assert all(0 <= v <= 1 for v in r.details["bbox"])


def test_stay_40s_then_leave_gives_entry_and_exit_with_dwell():
    def path(t):
        if t >= 50:
            return None
        return [person(3, 0.6 if 2 <= t < 42 else 0.2, 0.7)]
    out = replay(pair(), path)
    assert codes(out) == ["entry", "exit"]
    (_, e), (tx, x) = out
    assert x.value == 40 and x.details["dwellSeconds"] == 40 and x.details["phase"] == "exit"
    assert x.details["trackId"] == e.details["trackId"] and x.details["enteredAt"] == e.details["enteredAt"]
    assert 43.4 <= tx <= 43.6                               # 1.5 s outside before the exit is sent


def test_lost_track_inside_exits_after_3s():
    out = replay(pair(), lambda t: ([person(4, 0.6, 0.7)] if t < 10 else []) if t < 20 else None)
    assert codes(out) == ["entry", "exit"]
    tx, x = out[1]
    assert 12.8 <= tx <= 13.1 and x.value == 10


def test_jitter_on_the_border_never_alerts():
    # feet hopping across the left edge (x = 0.4) every frame for 2 s: never 3 frames in a row inside
    out = replay(pair(), lambda t: [person(5, 0.41 if int(round(t * FPS)) % 2 else 0.39, 0.7)] if t < 2 else None)
    assert out == []
    # two frames in, one out, for 2 s: still no entry
    out = replay(pair(), lambda t: [person(6, 0.39 if int(round(t * FPS)) % 3 == 2 else 0.41, 0.7)] if t < 2 else None)
    assert out == []


def test_standing_in_front_of_the_zone_does_not_count():
    # box centre inside the zone, feet below it
    out = replay(pair(), lambda t: [Track(8, "person", 0.9, (0.55, 0.6, 0.65, 0.95), 0.9, 10)] if t < 5 else None)
    assert out == []


def test_re_entry_within_cooldown_no_second_entry_but_exits():
    def path(t):
        if t >= 40:
            return None
        inside = 1 <= t < 6 or 12 <= t < 18            # second stay starts 11 s after the first entry
        return [person(9, 0.6 if inside else 0.2, 0.7)]
    out = replay(pair(), path)
    assert codes(out) == ["entry", "exit", "exit"]
    # after the cooldown, the same track alerts again (a fresh device: no state from the run above)
    _ZONE_VISITS.clear()
    out = replay(pair(cooldownSeconds=5), path)
    assert codes(out) == ["entry", "exit", "entry", "exit"]


def test_low_confidence_is_ignored():
    out = replay(pair(), lambda t: [person(10, 0.6, 0.7, conf=0.3)] if t < 5 else None)
    assert out == []


def test_outside_schedule_no_entry_and_inside_at_end_still_exits():
    out = replay(pair(schedule={"from": "08:00", "to": "09:00"}),
                 lambda t: [person(11, 0.6 if t < 10 else 0.2, 0.7)] if t < 15 else None)
    assert out == []
    # schedule ends at 22:14:00 = 40 s in; they stay until 60 s: entry, and still an exit
    out = replay(pair(schedule={"from": "22:00", "to": "22:14"}),
                 lambda t: [person(12, 0.6 if t < 60 else 0.2, 0.7)] if t < 65 else None)
    assert codes(out) == ["entry", "exit"] and out[1][1].value == 60
    # walked in when the schedule started (22:14 = 40 s) while already inside: entry then
    out = replay(pair(schedule={"from": "22:14", "to": "23:00"}),
                 lambda t: [person(13, 0.6, 0.7)] if t < 45 else None)
    assert codes(out) == ["entry"] and 39.9 <= out[0][0] <= 40.1


def test_exit_carries_the_identity_the_engine_added_to_the_entry():
    entry, exit_ = pair()

    def path(t):
        return [person(14, 0.6 if t < 5 else 0.2, 0.7)] if t < 8 else None
    out = []
    for i in range(80):
        t = i / FPS
        tracks = path(t)
        ctx = FrameCtx("cam_1", t, T0 + t, 1280, 720, tracks)
        for r in entry.frame(ctx):
            r.details.update(employeeId="emp_1", employeeCode="EMP-105", faceScore=0.71, via="face")  # as _attach_identity
            out.append(r)
        out += exit_.frame(ctx)
    assert [r.code for r in out] == ["restricted_area_entry", "restricted_area_exit"]
    assert out[1].details["employeeId"] == "emp_1" and out[1].details["employeeCode"] == "EMP-105"


def test_only_exit_configured_still_reports_stays():
    h = EVENT_HANDLERS["restricted_area_exit"]({"id": "cam_1"}, ev("restricted_area_exit"), UPLOAD, "UTC")
    out = replay([h], lambda t: [person(15, 0.6 if t < 5 else 0.2, 0.7)] if t < 8 else None)
    assert codes(out) == ["exit"] and out[0][1].value == 5


def test_restricted_area_needs_a_zone_and_runs_all_hours():
    with pytest.raises(ValueError, match="needs a zone"):
        EVENT_HANDLERS["restricted_area_entry"]({"id": "c"}, ev("restricted_area_entry", zone=None), UPLOAD, "UTC")
    assert unsupported_reason("restricted_area_entry") is None and unsupported_reason("restricted_area_exit") is None
    h = pair()[0]
    assert h.all_hours and h.labels == {"person"}


def test_snapshot_draws_the_zone():
    img = np.zeros((100, 200, 3), np.uint8)
    out = draw_boxes(img, [], zones=[ZONE])
    assert out[40, 80:160].any() and not img.any()


# --- heartbeat: every event either runs or is listed as stopped -------------------------------------------
def test_heartbeat_lists_events_that_are_not_running():
    rt = SimpleNamespace(needs_detector=lambda: False, needs_stats=lambda: False, unsupported=[
        {"camera": "c1", "event": "restricted_area_exit", "reason": "no handler for this event on this device yet",
         "model": None},
        {"camera": "c1", "event": "restricted_area_entry", "reason": "handler failed to start: needs a zone",
         "model": None},
        {"camera": "c1", "event": "fall_detection", "reason": "needs the pose model", "model": "pose"}])
    eng = SimpleNamespace(cams={"c1": rt}, eff={"deviceEvents": [{"code": "high_cpu_usage"}, {"code": "ups_on_battery"}]},
                          fire_model=None)
    rep = CloudReporter(SimpleNamespace(software_version="2.0.0"), None, None, eng, None)
    m = {x["key"]: x for x in rep.models()}
    assert m["pose"]["status"] == "stopped"
    assert m["restricted_area_exit"] == {"key": "restricted_area_exit", "status": "stopped",
                                         "message": "restricted_area_exit: no handler in software 2.0.0"}
    assert "needs a zone" in m["restricted_area_entry"]["message"]
    assert "ups_on_battery" in m and "high_cpu_usage" not in m
    assert all(len(x["key"]) <= 30 and len(x.get("message") or "") <= 200 for x in m.values())


def test_heartbeat_models_capped_at_20():
    rt = SimpleNamespace(needs_detector=lambda: False, needs_stats=lambda: False, unsupported=[
        {"camera": "c1", "event": f"future_event_{i}", "reason": "no handler", "model": None} for i in range(30)])
    eng = SimpleNamespace(cams={"c1": rt}, eff={}, fire_model=None)
    out = CloudReporter(SimpleNamespace(software_version="2.0.0"), None, None, eng, None).models()
    assert len(out) == 20 and out[-1]["key"] == "events" and "30 events" in out[-1]["message"]


# --- live findings: tracker id switches at a far door, per-person cooldown, separately drawn exit zone ------
def test_new_track_id_for_the_same_person_continues_the_stay():
    def path(t):
        if t >= 30:
            return None
        if t < 8:
            return [person(20, 0.6, 0.7)]
        if t < 8.5:
            return []                                   # lost for half a second
        if t < 20:
            return [person(21, 0.61, 0.7)]              # same spot, new id
        return [person(21, 0.2, 0.7)]
    out = replay(pair(), path)
    assert codes(out) == ["entry", "exit"]
    (_, e), (_, x) = out
    assert x.details["trackId"] == e.details["trackId"] == 20 and x.value == 20


def test_same_person_on_a_new_track_after_leaving_is_within_the_cooldown():
    class Faces:   # the engine's identity tracker: both tracks are EMP-1
        def who(self, tid):
            return {"employeeId": "emp_1", "trackId": tid}
    hs = pair()

    def path(t):
        if t < 5:
            return [person(30, 0.6, 0.7)]
        if t < 10:
            return [person(30, 0.2, 0.7)]               # walks out
        if t < 15:
            return [person(31, 0.6, 0.7)]               # back in under a new id, 10 s later
        return [person(31, 0.2, 0.7)] if t < 20 else None
    out, i = [], 0
    while (tracks := path(i / FPS)) is not None:
        ctx = FrameCtx("cam_1", i / FPS, T0 + i / FPS, 1280, 720, tracks, faces=Faces())
        for h in hs:
            out += h.frame(ctx)
        i += 1
    assert [r.code[16:] for r in out] == ["entry", "exit", "exit"]
    assert out[2].details["employeeId"] == "emp_1"


def test_exit_follows_the_entry_zone_and_confidence():
    other = [[0.41, 0.41], [0.79, 0.41], [0.79, 0.88], [0.41, 0.88]]
    cam = {"id": "cam_1", "events": [ev("restricted_area_entry"),
                                     ev("restricted_area_exit", zone=other, minConfidence=0.75)]}
    hs = [EVENT_HANDLERS[e["code"]](cam, e, UPLOAD, "UTC") for e in cam["events"]]
    assert hs[0].visits is hs[1].visits and hs[1].zone == ZONE
    out = replay(hs, lambda t: [person(40, 0.6 if t < 5 else 0.2, 0.7, conf=0.6)] if t < 8 else None)
    assert codes(out) == ["entry", "exit"]


# --- more zone types: temple, hazard, defect area, wall collision ---------------------------------------------
@pytest.mark.parametrize("family,name", [("temple_zone", "temple"), ("hazard_zone", "hazard"),
                                         ("defect_area", "defect area")])
def test_other_zone_types_entry_and_exit(family, name):
    hs = [EVENT_HANDLERS[f"{family}_{p}"]({"id": "cam_1"}, ev(f"{family}_{p}"), UPLOAD, "UTC") for p in ("entry", "exit")]
    out = replay(hs, lambda t: [person(50, 0.6 if t < 6 else 0.2, 0.7)] if t < 9 else None)
    assert [r.code for _, r in out] == [f"{family}_entry", f"{family}_exit"]
    assert out[0][1].details["zone"] == name and out[0][1].boxes[0][1].startswith(name.upper())
    assert out[1][1].value == 6 and out[1][1].details["enteredAt"] == out[0][1].details["enteredAt"]


def test_zone_types_on_the_same_polygon_each_alert():
    cam = {"id": "cam_1", "events": [ev("restricted_area_entry"), ev("hazard_zone_entry")]}
    hs = [EVENT_HANDLERS[e["code"]](cam, e, UPLOAD, "UTC") for e in cam["events"]]
    out = replay(hs, lambda t: [person(51, 0.6, 0.7)] if t < 3 else None)
    assert sorted(r.code for _, r in out) == ["hazard_zone_entry", "restricted_area_entry"]


def test_wall_collision_with_a_line():
    wall = {"from": {"x": 0.3, "y": 0.8}, "to": {"x": 0.9, "y": 0.8}}
    h = EVENT_HANDLERS["wall_collision"]({"id": "cam_1"}, ev("wall_collision", zone=None, line=wall), UPLOAD, "UTC")
    # walks towards the wall: feet at y 0.6 -> 0.79 (touching), stays 1 s, steps back
    out = replay([h], lambda t: [person(52, 0.6, 0.6 + min(t, 4) * 0.0475 if t < 6 else 0.6)] if t < 9 else None)
    assert [r.code for _, r in out] == ["wall_collision"]
    r = out[0][1]
    assert r.details["phase"] == "collision" and r.details["zone"] == "wall" and r.value is None and r.snapshot
    # walking along at a distance never touches it
    h2 = EVENT_HANDLERS["wall_collision"]({"id": "cam_1"}, ev("wall_collision", zone=None, line=wall), UPLOAD, "UTC")
    assert replay([h2], lambda t: [person(53, 0.3 + t * 0.05, 0.7)] if t < 10 else None) == []


def test_wall_collision_needs_a_zone_or_line():
    with pytest.raises(ValueError, match="a zone or a line"):
        EVENT_HANDLERS["wall_collision"]({"id": "c"}, ev("wall_collision", zone=None), UPLOAD, "UTC")


# --- scene areas: one config entry per drawn area (camera + code + areaId) ------------------------------------
A1 = [[0.05, 0.4], [0.35, 0.4], [0.35, 0.9], [0.05, 0.9]]
A2 = [[0.6, 0.4], [0.95, 0.4], [0.95, 0.9], [0.6, 0.9]]


def area_ev(code, area_id, zone, area_type="hazard", **settings):
    return {"code": code, "kind": "alert", "category": "scene_areas", "areaType": area_type, "areaId": area_id,
            "settings": {"minConfidence": 0.5, "cooldownSeconds": 60, "schedule": None, "threshold": None,
                         "zone": zone, "line": None, "zoneName": None, **settings}}


def hazard_cam(*areas, cam_id="cam_1"):
    evs = []
    for aid, zone in areas:
        evs += [area_ev("hazard_zone_entry", aid, zone), area_ev("hazard_zone_exit", aid, zone)]
    return {"id": cam_id, "name": "floor", "events": evs}


def run_rt(rt, path, start, end):
    out, i = [], 0
    while (t := start + i / FPS) < end:
        ctx = FrameCtx(rt.id, t, T0 + t, 1280, 720, path(t))
        for h in rt.frame_handlers:
            for r in h.frame(ctx):
                out.append((h, r))
        i += 1
    return out


def test_two_hazard_areas_entry_exit_pairs_per_area():
    cam = hazard_cam(("area1", A1), ("area2", A2))
    hs = [EVENT_HANDLERS[e["code"]](cam, e, UPLOAD, "UTC") for e in cam["events"]]
    assert len(hs) == 4 and hs[0].visits is hs[1].visits and hs[0].visits is not hs[2].visits

    def path(t):            # area 1 for 10 s, then walks over into area 2
        x = 0.2 if t < 10 else (0.5 if t < 11 else 0.8)
        return [person(60, x, 0.7)]
    out = replay(hs, lambda t: path(t) if t < 20 else None)
    got = [(r.code[12:], r.details["areaId"]) for _, r in out]
    assert got[0] == ("entry", "area1")
    assert sorted(got[1:]) == [("entry", "area2"), ("exit", "area1")]
    for _, r in out:
        assert r.details["areaType"] == "hazard" and r.details["zone"] == "hazard"
    exit1 = next(r for _, r in out if r.code == "hazard_zone_exit")
    assert exit1.details["enteredAt"] == out[0][1].details["enteredAt"] and exit1.value == 10


def test_cooldowns_are_independent_per_area():
    cam = hazard_cam(("area1", A1), ("area2", A2))
    hs = [EVENT_HANDLERS[e["code"]](cam, e, UPLOAD, "UTC") for e in cam["events"]]

    def path(t):            # 1 -> 2 -> back to 1 within the 60 s cooldown
        x = 0.2 if t < 5 else 0.8 if t < 10 else 0.2
        return [person(61, x, 0.7)] if t < 20 else None
    entries = [r.details["areaId"] for _, r in replay(hs, path) if r.code == "hazard_zone_entry"]
    assert entries == ["area1", "area2"]      # area 2 not blocked by area 1's cooldown; area 1 again is


def test_zone_name_wins_over_area_type():
    e = area_ev("hazard_zone_entry", "a9", A1, zoneName="Press machine")
    h = EVENT_HANDLERS[e["code"]]({"id": "cam_1", "events": [e]}, e, UPLOAD, "UTC")
    out = replay([h], lambda t: [person(62, 0.2, 0.7)] if t < 2 else None)
    assert out[0][1].details["zone"] == "Press machine" and out[0][1].details["areaId"] == "a9"


def test_config_update_keeps_unchanged_areas_and_drops_removed_ones_without_exit():
    from vision.engine.core import CameraRuntime
    rt = CameraRuntime(hazard_cam(("area1", A1), ("area2", A2)), UPLOAD, "UTC", 10)
    both = lambda t: [person(70, 0.2, 0.7), person(71, 0.8, 0.7)]          # one person in each area
    out = run_rt(rt, both, 0, 5)
    assert sorted(r.details["areaId"] for _, r in out) == ["area1", "area2"]
    entered = next(r.details["enteredAt"] for _, r in out if r.details["areaId"] == "area1")
    # new config version: area 2 deleted, area 1 unchanged (a new dict, as after a config download)
    rt.cfg = hazard_cam(("area1", [list(p) for p in A1]))
    rt.build(UPLOAD, "UTC")
    assert len(rt.handlers) == 2
    assert not [k for k in _ZONE_VISITS if k[2] == "area2"]                 # its state is gone
    out = run_rt(rt, lambda t: [person(70, 0.2, 0.7)] if t < 12 else [person(70, 0.5, 0.7)], 5, 20)
    assert [(r.code[12:], r.details["areaId"]) for _, r in out] == [("exit", "area1")]   # no area 2 exit, no new entry
    assert out[0][1].details["enteredAt"] == entered and out[0][1].value == 12


def test_wall_collision_area_zone_no_line():
    e = area_ev("wall_collision", "w1", A2, area_type="wall")
    h = EVENT_HANDLERS["wall_collision"]({"id": "cam_1", "events": [e]}, e, UPLOAD, "UTC")
    out = replay([h], lambda t: [person(80, 0.5 if t < 2 else 0.8, 0.7)] if t < 8 else None)
    assert [r.code for _, r in out] == ["wall_collision"]
    assert out[0][1].details["areaId"] == "w1" and out[0][1].details["phase"] == "collision"


def test_presence_events_alert_once_per_person():
    for code in ("wall_breach", "custom_area_entry", "storage_area_access", "shadow_area_presence"):
        _ZONE_VISITS.clear()
        e = area_ev(code, "x1", A2, area_type="custom")
        h = EVENT_HANDLERS[code]({"id": "cam_1", "events": [e]}, e, UPLOAD, "UTC")
        out = replay([h], lambda t: [person(81, 0.8 if t < 5 else 0.2, 0.7)] if t < 8 else None)
        assert [r.code for _, r in out] == [code], code


def test_temple_crowd_and_work_area_unattended():
    e = area_ev("temple_area_crowd", "t1", A2, area_type="temple", threshold=3)
    h = EVENT_HANDLERS[e["code"]]({"id": "cam_1", "events": [e]}, e, UPLOAD, "UTC")
    crowd = lambda t: [person(90 + i, 0.65 + i * 0.1, 0.7) for i in range(3)] if t < 15 else None
    out = replay([h], crowd)
    assert [r.value for _, r in out] == [3] and 9.9 <= out[0][0] <= 10.2
    e = area_ev("work_area_unattended", "w2", A1, area_type="work", threshold=30)
    h = EVENT_HANDLERS[e["code"]]({"id": "cam_1", "events": [e]}, e, UPLOAD, "UTC")
    out = replay([h], lambda t: ([person(95, 0.2, 0.7)] if t < 5 else []) if t < 40 else None)
    assert len(out) == 1 and out[0][1].value == 30 and 34.9 <= out[0][0] <= 35.2


def test_parking_overstay_and_doorway_blocked():
    e = area_ev("parking_overstay", "p1", A2, area_type="parking", threshold=20)
    h = EVENT_HANDLERS[e["code"]]({"id": "cam_1", "events": [e]}, e, UPLOAD, "UTC")
    car = lambda t: [Track(100, "car", 0.9, (0.65, 0.5, 0.9, 0.8), 0.9, 10)] if t < 40 else None
    out = replay([h], car)
    assert len(out) == 1 and out[0][1].value == 20 and out[0][1].details["object"] == "car"
    e = area_ev("doorway_blocked", "d1", A2, area_type="doorway", threshold=15)
    h = EVENT_HANDLERS[e["code"]]({"id": "cam_1", "events": [e]}, e, UPLOAD, "UTC")
    box = lambda t: [Track(101, "suitcase", 0.8, (0.7, 0.6, 0.8, 0.75), 0.8, 10)] if t < 30 else None
    out = replay([h], box)
    assert len(out) == 1 and out[0][1].details["object"] == "suitcase"


def test_unsupported_scene_area_event_is_reported():
    assert "change-detection" in unsupported_reason("defect_area_change")
    from vision.engine.core import CameraRuntime
    cam = {"id": "cam_9", "events": [area_ev("defect_area_change", "z1", A1, area_type="defect")]}
    rt = CameraRuntime(cam, UPLOAD, "UTC", 10)
    assert rt.handlers == [] and rt.unsupported[0]["event"] == "defect_area_change"


# --- temple drawn on a wall shelf (live, tracker 2): standing at it counts, sitting below it does not --------
TEMPLE = [[0.032, 0], [0.144, 0], [0.174, 0.192], [0.066, 0.211]]


def test_box_polygon_overlap():
    from vision.engine.geometry import box_polygon_overlap, polygon_area
    sq = [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]]
    assert abs(polygon_area(sq) - 0.16) < 1e-9
    assert abs(box_polygon_overlap((0.4, 0.4, 1, 1), sq) - 0.04) < 1e-9
    assert box_polygon_overlap((0.7, 0.7, 0.9, 0.9), sq) == 0
    assert abs(box_polygon_overlap((0, 0, 1, 1), sq) - 0.16) < 1e-9


def test_temple_on_a_wall_shelf_alerts_for_someone_standing_at_it():
    e = area_ev("temple_zone_entry", "f9do3buqfa", TEMPLE, area_type="temple")
    cam = {"id": "cam_2", "events": [e, area_ev("temple_zone_exit", "f9do3buqfa", TEMPLE, area_type="temple")]}
    hs = [EVENT_HANDLERS[x["code"]](cam, x, UPLOAD, "UTC") for x in cam["events"]]
    seated_below = Track(1, "person", 0.9, (0.08, 0.19, 0.135, 0.26), 0.9, 10)     # desk under the shrine
    standing = Track(2, "person", 0.85, (0.06, 0.08, 0.13, 0.30), 0.85, 10)        # in front of the shrine
    out = replay(hs, lambda t: ([seated_below] + ([standing] if 5 <= t < 15 else [])) if t < 20 else None)
    assert [(r.code[12:], r.details["trackId"]) for _, r in out] == [("entry", 2), ("exit", 2)]
    assert out[1][1].value == 10


def test_hazard_floor_area_keeps_the_feet_rule():
    e = area_ev("hazard_zone_entry", "h1", TEMPLE)
    h = EVENT_HANDLERS[e["code"]]({"id": "cam_2", "events": [e]}, e, UPLOAD, "UTC")
    assert replay([h], lambda t: [Track(2, "person", 0.85, (0.06, 0.08, 0.13, 0.30), 0.85, 10)] if t < 5 else None) == []


def test_temple_crowd_counts_people_standing_at_the_shelf():
    e = area_ev("temple_area_crowd", "f9", TEMPLE, area_type="temple", threshold=2)
    h = EVENT_HANDLERS[e["code"]]({"id": "cam_2", "events": [e]}, e, UPLOAD, "UTC")
    two = [Track(2, "person", 0.85, (0.06, 0.08, 0.13, 0.30), 0.85, 10),
           Track(3, "person", 0.85, (0.10, 0.07, 0.17, 0.31), 0.85, 10)]
    out = replay([h], lambda t: two if t < 15 else None)
    assert [r.value for _, r in out] == [2]
