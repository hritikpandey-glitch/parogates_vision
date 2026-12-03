"""Event engine: geometry, schedules, confirmation, cooldowns, counting, head count, grouping, spool, config
diffing / licence filtering, the edge client's status handling and the uploader."""
import datetime as dt
import json
from types import SimpleNamespace

import httpx
import pytest

from vision.engine.config_sync import diff, effective_config
from vision.engine.edge import EdgeClient, EdgeDenied, EdgeOffline
from vision.engine.geometry import LineCounter, in_schedule, line_side, point_in_polygon
from vision.engine.handlers import (EVENT_HANDLERS, CameraState, FrameCtx, GroupingHandler, HeadCountHandler,
                                    OfflineHandler, Track, unsupported_reason)
from vision.engine.rules import Confirm, Cooldown, HeadCount, IntervalTotal, clusters
from vision.engine.spool import Spool
from vision.engine.streams import describe_error, mask_url, substream_url
from vision.engine.uploader import Uploader

SQUARE = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
VLINE = {"from": {"x": 0.5, "y": 0.0}, "to": {"x": 0.5, "y": 1.0}, "direction": "any"}


# --- geometry ---------------------------------------------------------------------------------------------
def test_point_in_polygon():
    assert point_in_polygon((0.5, 0.5), SQUARE)
    assert not point_in_polygon((0.1, 0.5), SQUARE)
    assert point_in_polygon((0.0, 0.0), None)          # null zone = whole frame
    concave = [[0, 0], [1, 0], [1, 1], [0.5, 0.4], [0, 1]]
    assert not point_in_polygon((0.5, 0.8), concave) and point_in_polygon((0.5, 0.2), concave)


def test_line_side_sign():
    # from (0.5,0) to (0.5,1): (to.x-from.x)*(P.y-from.y) - (to.y-from.y)*(P.x-from.x) = -(P.x-0.5)
    assert line_side(VLINE, (0.4, 0.5)) == 1 and line_side(VLINE, (0.6, 0.5)) == -1 and line_side(VLINE, (0.5, 0.3)) == 0


def walk(counter, tid, xs, y=0.5):
    return [counter.update(tid, (x, y)) for x in xs]


def test_crossing_needs_three_frames_and_counts_once():
    c = LineCounter(dict(VLINE))
    out = walk(c, 1, [0.4, 0.45, 0.6, 0.62])
    assert out == [0, 0, 0, 0]                       # only 2 frames on the new side so far
    assert walk(c, 1, [0.64]) == [-1]                # third frame: confirmed (positive -> negative = backward)
    assert walk(c, 1, [0.4, 0.4, 0.4, 0.7, 0.7, 0.7]) == [0] * 6   # never counted twice


def test_crossing_direction_filter_and_jitter():
    fwd = LineCounter({**VLINE, "direction": "forward"})     # forward = negative -> positive = right -> left
    assert sum(walk(fwd, 1, [0.6, 0.4, 0.4, 0.4])) == 1
    assert sum(walk(fwd, 2, [0.4, 0.6, 0.6, 0.6])) == 0       # backward ignored
    back = LineCounter({**VLINE, "direction": "backward"})
    assert sum(walk(back, 3, [0.4, 0.6, 0.6, 0.6])) == -1
    jit = LineCounter(dict(VLINE))
    assert walk(jit, 4, [0.4, 0.51, 0.49, 0.51, 0.49, 0.51, 0.49]) == [0] * 7   # wobble on the line: no count


def test_crossing_beside_segment_ignored():
    short = {"from": {"x": 0.5, "y": 0.0}, "to": {"x": 0.5, "y": 0.4}, "direction": "any"}
    c = LineCounter(short)
    assert sum(walk(c, 1, [0.4, 0.6, 0.6, 0.6], y=0.9)) == 0


def test_schedule_across_midnight():
    sched = {"from": "22:00", "to": "06:00"}
    jhb = "Africa/Johannesburg"  # UTC+2
    at = lambda h, m=0: dt.datetime(2026, 11, 20, h, m, tzinfo=dt.timezone.utc)
    assert in_schedule(sched, jhb, at(21))          # 23:00 local
    assert in_schedule(sched, jhb, at(2))           # 04:00 local
    assert not in_schedule(sched, jhb, at(10))      # 12:00 local
    assert not in_schedule(sched, jhb, at(4))       # 06:00 local: end is exclusive
    assert in_schedule(None, jhb, at(10))
    assert in_schedule({"from": "08:00", "to": "17:00"}, jhb, at(7)) and not in_schedule({"from": "08:00", "to": "17:00"}, jhb, at(15))


# --- rules ------------------------------------------------------------------------------------------------
def test_n_of_m_confirmation():
    c = Confirm(n=4, m=6, min_sec=1.0)
    seq = [True, False, True, True, True]
    assert [c.push("k", ok, 0.8, t * 0.2) for t, ok in enumerate(seq)] == [False] * 5   # 4 of 5 at t=0.8 s
    assert c.push("k", True, 0.6, 1.0) is False   # held since 0.8 s only
    assert c.push("k", True, 0.6, 1.9) is True
    assert 0.6 <= c.confidence("k") <= 0.8
    assert c.push("k", False, 0, 2.0) is True and c.push("k", False, 0, 2.1) is True  # still 4 of last 6
    assert c.push("k", False, 0, 2.2) is False


def test_low_confidence_frames_do_not_count():
    c = Confirm(n=2, m=3, min_sec=0)
    assert not c.push("k", False, 0.3, 0) and not c.push("k", False, 0.3, 1)


def test_cooldown_per_camera_and_track():
    cd = Cooldown(60)
    assert cd.ready("cam", 0)
    cd.fire("cam", 0, track=7)
    assert not cd.ready("cam", 59) and cd.ready("cam", 60)
    assert cd.track_done(7) and not cd.track_done(8)
    assert Cooldown(0).ready("cam", 0)


def test_interval_totals_skip_zero():
    it = IntervalTotal(60, now=0)
    it.add(0.9)
    it.add(0.7)
    assert it.flush(30) is None
    assert it.flush(60) == (2, 0.8)
    assert it.flush(120) is None     # nothing in the second interval: skipped


def test_head_count_median_and_hourly_zero():
    hc = HeadCount()
    for t, n in enumerate([3, 3, 9, 3, 3]):    # one bad frame (9) doesn't count
        hc.add(t, n, 0.9)
    assert hc.due(5) == 3
    assert hc.due(100) is None                 # < 5 min, no big change
    for t in range(101, 115):
        hc.add(t, 7, 0.9)
    assert hc.due(115) == 7                    # change >= 3: sent now
    for t in range(120, 135):
        hc.add(t, 0, 1.0)
    assert hc.due(135) == 0                    # dropped by >= 3 to empty: sent now
    for t in range(136, 150):
        hc.add(t, 0, 1.0)
    assert hc.due(135 + 600) is None           # still empty: zero only hourly
    hc.add(135 + 3600, 0, 1.0)
    assert hc.due(135 + 3600) == 0


def test_clusters():
    pts = [(1, 0.10, 0.1), (2, 0.15, 0.1), (3, 0.2, 0.12), (4, 0.9, 0.9), (5, 0.95, 0.9)]
    groups = sorted(sorted(g) for g in clusters(pts, 0.08))
    assert groups == [[1, 2, 3], [4, 5]]


# --- handlers -----------------------------------------------------------------------------------------------
CAM = {"id": "cam_1"}
UPLOAD = {"countIntervalSeconds": 60}


def ev(code, **settings):
    return {"code": code, "kind": "alert", "settings": {"minConfidence": 0.5, "cooldownSeconds": 0, **settings}}


def person(tid, x, y=0.5, conf=0.9, w=0.12, h=0.3):
    return Track(tid, "person", conf, (x - w / 2, y - h, x + w / 2, y), conf, 10)


def ctx(now, tracks):
    return FrameCtx("cam_1", now, 1_700_000_000 + now, 1280, 720, tracks)


def test_person_counting_line_interval():
    h = EVENT_HANDLERS["person_counting"](CAM, ev("person_counting", line=VLINE), UPLOAD, None)
    t = 0.0
    for x in [0.3, 0.4, 0.6, 0.62, 0.64, 0.66]:      # person 1 crosses
        h.frame(ctx(t, [person(1, x)]))
        t += 0.2
    for x in [0.7, 0.6, 0.4, 0.38, 0.36]:            # person 2 crosses the other way
        h.frame(ctx(t, [person(2, x)]))
        t += 0.2
    h.frame(ctx(t, [person(3, 0.3, conf=0.2)]))       # low-confidence track never counts
    assert h.tick(30, 0, CameraState()) == []
    res = h.tick(61, 0, CameraState())
    assert len(res) == 1 and res[0].value == 2 and res[0].details == {"intervalSeconds": 60}
    assert 0 < res[0].confidence <= 1 and not res[0].snapshot


def test_grouping_needs_threshold_people_for_60s():
    h = GroupingHandler(CAM, ev("office_grouping", threshold=4), UPLOAD, None)
    group = [person(i, 0.3 + i * 0.03) for i in range(4)]
    out = []
    for t in range(0, 70, 2):
        out += h.frame(ctx(float(t), group))
    assert len(out) == 1 and out[0].value == 4 and out[0].details["durationSec"] >= 60 and out[0].snapshot
    three = [person(i, 0.3 + i * 0.03) for i in range(3)]
    assert all(not h.frame(ctx(float(t), three)) for t in range(70, 200, 2))


def test_head_count_handler_uses_zone_and_feet():
    h = HeadCountHandler(CAM, ev("head_count", zone=SQUARE), UPLOAD, None)
    tracks = [person(1, 0.5, 0.6), person(2, 0.5, 0.9), person(3, 0.3, 0.7)]   # #2's feet are outside the zone
    for t in range(10):
        h.frame(ctx(float(t), tracks))
    res = h.tick(10.0, 0, CameraState())
    assert res[0].value == 2


def test_camera_offline_once_per_outage():
    h = OfflineHandler(CAM, ev("camera_offline", threshold=60), UPLOAD, None)
    st = CameraState(status="offline", offline_since=100.0)
    assert h.tick(150, 1000, st) == []
    res = h.tick(161, 1000, st)
    assert res[0].details["offlineSeconds"] == 61 and res[0].wall == 1000 - 61
    assert h.tick(200, 1000, st) == []
    st.status, st.offline_since = "online", None
    h.tick(201, 1000, st)
    assert len(h.tick(400, 1000, CameraState(status="offline", offline_since=300.0))) == 1


def test_unsupported_codes_have_reasons():
    assert unsupported_reason("person_counting") is None
    assert unsupported_reason("desk_working_time") is None and unsupported_reason("mobile_phone_usage") is None
    assert "pose" in unsupported_reason("fall_detection")
    assert "face" in unsupported_reason("employee_attendance")
    assert unsupported_reason("some_new_event") == "no handler for this event on this device yet"


# --- streams helpers --------------------------------------------------------------------------------------
def test_stream_helpers():
    assert mask_url("rtsp://admin:secret@10.0.0.2:554/x") == "rtsp://admin:••••@10.0.0.2:554/x"
    assert substream_url("rtsp://a:b@h/Streaming/Channels/101") == "rtsp://a:b@h/Streaming/Channels/102"
    assert substream_url("rtsp://h/cam/realmonitor?channel=1&subtype=0") == "rtsp://h/cam/realmonitor?channel=1&subtype=1"
    assert substream_url("rtsp://h/live") is None
    assert describe_error("Unauthorized (401)") == ("error", "RTSP 401: wrong camera password")
    assert describe_error("Could not open resource for reading and writing. Timeout")[0] == "offline"


# --- config ---------------------------------------------------------------------------------------------
def cfg(*cams, version="v1"):
    return {"version": version, "timezone": "Africa/Johannesburg", "cameras": list(cams),
            "deviceEvents": [{"code": "high_cpu_usage"}, {"code": "low_storage"}]}


def cam(cid, url="rtsp://h/1", events=("person_counting",)):
    return {"id": cid, "streamUrl": url, "events": [{"code": c, "settings": {}} for c in events]}


def test_effective_config_enforces_licence():
    payload = {"cams": 2, "events": ["person_counting", "high_cpu_usage"]}
    eff = effective_config(cfg(cam("a", events=("person_counting", "head_count")), cam("b"), cam("c")), payload)
    assert [c["id"] for c in eff["cameras"]] == ["a", "b"]
    assert [e["code"] for e in eff["cameras"][0]["events"]] == ["person_counting"]
    assert [e["code"] for e in eff["deviceEvents"]] == ["high_cpu_usage"]
    assert {"camera": "c", "reason": "licence allows 2 cameras"} in eff["dropped"]
    assert eff["upload"]["maxBatch"] == 10


def test_config_diff():
    old = cfg(cam("a"), cam("b"), cam("c"))
    new = cfg(cam("a"), cam("b", url="rtsp://h/2"), cam("c", events=("head_count",)), cam("d"), version="v2")
    d = diff(old, new)
    assert d == {"added": ["d"], "removed": [], "urlChanged": ["b"], "rulesChanged": ["c"]}
    assert diff(new, cfg(cam("a")))["removed"] == ["b", "c", "d"]
    assert diff(None, old)["added"] == ["a", "b", "c"]


# --- spool --------------------------------------------------------------------------------------------------
def inc(i, **kw):
    return {"id": f"id-{i}", "cameraId": "cam_1", "eventCode": "x", "occurredAt": "2026-11-20T00:00:00.000Z",
            "confidence": 0.9, "value": None, "details": {}, **kw}


def test_spool_order_dedupe_retry(tmp_path):
    sp = Spool(tmp_path)
    sp.add(inc(1), b"\xff\xd8jpeg")
    sp.add(inc(2))
    sp.add(inc(1))                                 # same id again: ignored
    b = sp.batch(10)
    assert [i["id"] for i in b] == ["id-1", "id-2"] and b[0]["_snapshot"] == b"\xff\xd8jpeg"
    sp.retry_later(["id-1"], now=1000)
    assert [i["id"] for i in sp.batch(10, now=1000)] == ["id-2"]
    assert [i["id"] for i in sp.batch(10, now=1006)] == ["id-1", "id-2"]
    sp.ack(["id-1", "id-2"])
    assert sp.stats()["items"] == 0 and not list((tmp_path / "snapshots").iterdir())
    assert (tmp_path.stat().st_mode & 0o777) == 0o700


def test_spool_cap_drops_oldest_low_severity_first(tmp_path):
    sp = Spool(tmp_path, max_items=3)
    sp.add(inc(1), severity="high")
    sp.add(inc(2), severity="low")
    sp.add(inc(3), severity="low")
    sp.add(inc(4), severity="critical")
    assert sorted(i["id"] for i in sp.batch(10)) == ["id-1", "id-3", "id-4"]
    assert sp.stats()["dropped"] == 1


# --- edge client ----------------------------------------------------------------------------------------
class FakeLicence:
    def __init__(self, verify="ok"):
        self.record = {"cloudUrl": "http://cloud", "licenseKey": "PGL1.old.sig"}
        self.device_id = "d" * 64
        self.verify_outcome = verify
        self.rejected: list[str] = []
        self.valid = True

    def license_key(self):
        return self.record["licenseKey"]

    def verify_now(self):
        if self.verify_outcome == "ok":
            self.record["licenseKey"] = "PGL1.new.sig"
        return self.verify_outcome

    def mark_rejected(self, msg):
        self.rejected.append(msg)
        self.valid = False

    def is_valid(self):
        return self.valid


SETTINGS = SimpleNamespace(api_prefix="/api/v1", cloud_base="http://cloud")


def client(handler, lic):
    return EdgeClient(SETTINGS, lic, transport=httpx.MockTransport(handler))


def test_edge_headers_and_401_verify_retry():
    seen = []

    def handler(req):
        seen.append((req.url.path, req.headers["authorization"], req.headers["x-device-id"]))
        if req.headers["authorization"] == "License PGL1.old.sig":
            return httpx.Response(401, json={"success": False, "message": "Licence key expired"})
        return httpx.Response(200, json={"success": True, "message": "OK", "data": {"x": 1}})

    lic = FakeLicence()
    status, data, _ = client(handler, lic).get("/config")
    assert status == 200 and data == {"x": 1}
    assert seen[0][0] == "/api/v1/edge/config" and seen[1][1] == "License PGL1.new.sig" and seen[0][2] == "d" * 64


def test_edge_401_twice_and_403_stop_the_device():
    lic = FakeLicence(verify="rejected")
    with pytest.raises(EdgeDenied):
        client(lambda r: httpx.Response(401, json={"success": False, "message": "Invalid licence key"}), lic).get("/config")
    assert lic.rejected == ["Invalid licence key"]
    lic = FakeLicence()
    msg = "Your organisation has been suspended. Contact Parogates support."
    with pytest.raises(EdgeDenied):
        client(lambda r: httpx.Response(403, json={"success": False, "message": msg}), lic).post("/heartbeat", {})
    assert lic.rejected == [msg]   # shown exactly as the cloud wrote it


def test_edge_429_pauses_and_5xx_is_offline():
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(429, json={"success": False, "message": "Too many requests"})

    c = client(handler, FakeLicence())
    with pytest.raises(EdgeOffline):
        c.get("/live")
    with pytest.raises(EdgeOffline):
        c.get("/live")           # paused: not even sent
    assert len(calls) == 1
    c2 = client(lambda r: httpx.Response(503, text="down"), FakeLicence())
    with pytest.raises(EdgeOffline):
        c2.get("/config")
    assert c2.offline_since is not None


def test_edge_304_passes_through():
    c = client(lambda r: httpx.Response(304), FakeLicence())
    assert c.get("/config", headers={"If-None-Match": '"v1"'})[0] == 304


# --- uploader -------------------------------------------------------------------------------------------
def test_uploader_handles_accepted_duplicates_rejected(tmp_path):
    sp = Spool(tmp_path)
    for i in range(4):
        sp.add(inc(i), b"\xff\xd8x" if i == 0 else None)
    bodies = []

    def handler(req):
        body = json.loads(req.content)
        bodies.append(body)
        return httpx.Response(200, json={"success": True, "data": {
            "accepted": ["id-0"], "duplicates": ["id-1"], "rejected": [{"id": "id-2", "reason": "Unknown camera"}]}})

    up = Uploader(client(handler, FakeLicence()), sp, FakeLicence(), lambda: {"maxBatch": 10})
    assert up.run_once() == 4
    sent = bodies[0]["incidents"]
    assert sent[0]["snapshot"] and sent[1]["snapshot"] is None and "_snapshot" not in sent[0]
    left = sp.batch(10, now=1e12)
    assert [i["id"] for i in left] == ["id-3"]        # not in the answer: retried later
    assert up.rejected == 1 and up.duplicates == 1 and up.sent == 1


def test_uploader_isolates_an_invalid_result(tmp_path):
    """The cloud refuses a whole batch for one bad result (e.g. a negative value): the others still go through and
    only the bad one is dropped."""
    sp = Spool(tmp_path)
    for i in range(3):
        sp.add(inc(i, value=-2 if i == 1 else 5))
    calls = []

    def handler(req):
        items = json.loads(req.content)["incidents"]
        calls.append([i["id"] for i in items])
        if any(i["value"] < 0 for i in items):
            return httpx.Response(400, json={"success": False, "message": "Validation failed",
                                             "errors": [{"field": "incidents[1].value"}]})
        return httpx.Response(200, json={"success": True, "data": {"accepted": [i["id"] for i in items]}})

    up = Uploader(client(handler, FakeLicence()), sp, FakeLicence(), lambda: {"maxBatch": 10})
    up.run_once()
    assert calls == [["id-0", "id-1", "id-2"], ["id-0"], ["id-1"], ["id-2"]]
    assert sp.batch(10, now=1e12) == [] and up.sent == 2 and up.rejected == 1


def test_uploader_keeps_spool_when_offline(tmp_path):
    sp = Spool(tmp_path)
    sp.add(inc(1))
    up = Uploader(client(lambda r: httpx.Response(502, text="bad gateway"), FakeLicence()), sp, FakeLicence(),
                  lambda: {"maxBatch": 10})
    up.run_once()
    assert sp.stats()["items"] == 1


# --- incident formatting --------------------------------------------------------------------------------
def test_snapshot_jpeg_limits_and_details_cap():
    import numpy as np
    from vision.engine.core import draw_boxes, encode_jpeg, iso_ms, trim_details
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (1440, 2560, 3), dtype=np.uint8)       # noise: worst case for JPEG size
    data = encode_jpeg(draw_boxes(img, [((0.1, 0.1, 0.4, 0.6), "person")]), 1280, 200)
    import cv2
    dec = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert data[:2] == b"\xff\xd8" and len(data) <= 200 * 1024 and max(dec.shape[:2]) <= 1280
    assert iso_ms(1795166412.0355) == "2026-11-20T09:20:12.035Z"
    big = trim_details({"trackIds": list(range(5000)), "label": "x"})
    assert len(json.dumps(big)) <= 4096 and big["trackIds"] == list(range(20))


def test_queue_alert_once_with_snapshot_and_rearm():
    from vision.engine.handlers import QueueHandler
    h = QueueHandler(CAM, ev("queue_too_long", threshold=3), UPLOAD, None)
    crowd = [person(i, 0.2 + i * 0.15) for i in range(3)]
    out = []
    for t in range(0, 64, 2):
        out += h.frame(ctx(float(t), crowd))
    assert len(out) == 1 and out[0].value == 3 and out[0].snapshot and len(out[0].boxes) == 3
    for t in range(64, 80, 2):
        assert h.frame(ctx(float(t), crowd[:1])) == []          # queue gone for > 10 s: re-armed
    out = [r for t in range(80, 150, 2) for r in h.frame(ctx(float(t), crowd))]
    assert len(out) == 1


# --- live view ------------------------------------------------------------------------------------------
def test_live_frame_format_and_bounded_queue():
    import struct as st
    from vision.engine.live import PENDING_MAX, LiveFrame, LiveSink, StreamConn
    sent = []
    conn = StreamConn.__new__(StreamConn)
    conn.conn = SimpleNamespace(send=sent.append)
    conn.send(1795166412035, b"\xff\xd8jpeg")
    chunk = sent[0]
    size, body = chunk.split(b"\r\n", 1)
    data = body[:-2]
    assert int(size, 16) == len(data) == 4 + 8 + 6
    n, t0 = st.unpack(">IQ", data[:12])
    assert n == 8 + 6 and t0 == 1795166412035 and data[12:] == b"\xff\xd8jpeg" and chunk.endswith(b"\r\n")

    sink = LiveSink({"id": "cam_1"}, None, None, {}, None)          # not started: offers just queue
    import time as _t
    now = int(_t.time() * 1000)
    for i in range(5):
        sink.offer(LiveFrame(None, now + i * 33, [], {}, 10.0, 1.0, seq=i))
    assert [f.seq for f in sink.pending] == [3, 4] and len(sink.pending) == PENDING_MAX
    assert sink.stats.dropped == 3
    sink.pending.clear()
    sink.offer(LiveFrame(None, now - 500, [], {}, 10.0, 1.0, seq=10))
    sink.offer(LiveFrame(None, now, [], {}, 10.0, 1.0, seq=11))        # the old one is > 66 ms older: dropped
    assert [f.seq for f in sink.pending] == [11]


def test_live_budget_shares_detector_fairly():
    from vision.engine.core import Engine
    eng = Engine(SimpleNamespace(), None, None, None)
    eng.infer_ms = 25.0                                            # capacity 0.85 * 40 = 34 detections/s
    cams = []
    for cid in ("a", "b", "c"):
        rt = SimpleNamespace(id=cid, target_fps=8.0, eff_fps=8.0, live_stride=1, needs_detector=lambda: True,
                             stream=SimpleNamespace(status="online", decode_fps=30.0))
        cams.append(rt)
        eng.watched[cid] = object()
    eng._budget(cams)
    assert [rt.live_stride for rt in cams] == [3, 3, 3]            # 90 frames/s over 34 detections/s
    eng.watched = {"a": object()}
    eng._budget(cams)                                              # one watched + two background at 8 fps
    assert cams[0].live_stride == 2 and cams[1].eff_fps == 8.0 and cams[2].eff_fps == 8.0


def test_overlay_draws_without_touching_source():
    import numpy as np
    from vision.engine.overlay import draw_live
    src = np.zeros((540, 960, 3), np.uint8)
    out = draw_live(src.copy(), [person(1, 0.5)], zones=[SQUARE], lines=[VLINE], hud=("cam", "12:00:00"),
                    alert="Queue Too Long", track_text={1: "group 3"})
    assert out.any() and not src.any()


# --- office: desk time, away, phone ---------------------------------------------------------------------
from vision.engine.handlers import AwayHandler, DeskTimeHandler, PhoneHandler   # noqa: E402

DESK = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


def seated(tid, x=0.5, top=0.2, h=0.5, conf=0.85, jitter=0.0):
    return Track(tid, "person", conf, (x - 0.1 + jitter, top, x + 0.1 + jitter, top + h), conf, 50)


def run(h, start, end, tracks_at, step=0.5):
    out, t = [], start
    while t < end:
        out += h.frame(FrameCtx("cam_1", t, 1_800_000_000 + t, 704, 480, tracks_at(t)))
        t += step
    return out


def test_desk_session_record_and_stretch():
    h = DeskTimeHandler(dict(CAM), ev("desk_working_time", zone=DESK, threshold=60), UPLOAD, None)
    sit = lambda t: [seated(1, jitter=0.01 * ((int(t) % 3) - 1))]
    assert run(h, 0, 100, sit) == []                                  # sitting, nothing sent yet
    assert run(h, 100, 101.5, lambda t: []) == []                     # a 1.5 s occlusion doesn't end it
    assert run(h, 101.5, 150, lambda t: [seated(7)]) == []            # new track id, same seat: same session
    out = run(h, 150, 160, lambda t: [])                              # gone
    assert len(out) == 1
    r = out[0]
    assert 140 <= r.value <= 150 and r.details["desk"] == "seat-1" and 0.8 <= r.confidence <= 0.9
    assert r.details["start"] < r.details["end"]


def test_desk_standing_up_ends_session_and_short_sit_is_not_counted():
    h = DeskTimeHandler(dict(CAM), ev("desk_working_time", zone=DESK, threshold=60), UPLOAD, None)
    run(h, 0, 90, lambda t: [seated(1, top=0.3, h=0.4)])
    assert run(h, 90, 100, lambda t: [seated(1, top=0.24, h=0.46)]) == []   # leaning / stretching: still seated
    out = run(h, 100, 110, lambda t: [seated(1, top=0.05, h=0.75)])       # head rises and body grows: stood up
    assert len(out) == 1 and 95 <= out[0].value <= 102
    h2 = DeskTimeHandler(dict(CAM), ev("desk_working_time", zone=DESK, threshold=60), UPLOAD, None)
    run(h2, 0, 30, lambda t: [seated(1)])
    assert run(h2, 30, 40, lambda t: []) == []                        # 30 s < threshold: not a session


def test_desk_splits_every_15_minutes():
    h = DeskTimeHandler(dict(CAM), ev("desk_working_time", zone=DESK, threshold=60), UPLOAD, None)
    out = run(h, 0, 1900, lambda t: [seated(1)], step=1.0)
    assert [r.value for r in out] == [900, 900]
    out = run(h, 1900, 1910, lambda t: [], step=1.0)
    assert len(out) == 1 and 95 <= out[0].value <= 105


def test_away_countdown_and_single_alert():
    h = AwayHandler(dict(CAM), ev("away_from_desk", zone=DESK, threshold=120, cooldownSeconds=60), UPLOAD, None)
    run(h, 0, 90, lambda t: [seated(1)])
    run(h, 90, 150, lambda t: [])
    st = h.state(150)[0]
    assert not st["occupied"] and 55 <= st["awaySec"] <= 62 and 58 <= st["remainingSec"] <= 65
    out = run(h, 150, 260, lambda t: [])
    assert len(out) == 1 and out[0].value >= 120 and out[0].snapshot and out[0].details["desk"] == "seat-1"
    assert run(h, 260, 400, lambda t: []) == []                       # one alert per absence
    run(h, 400, 420, lambda t: [seated(9)])                           # back at the desk
    assert h.state(420)[0]["occupied"]


def test_away_not_alerted_when_back_in_time():
    h = AwayHandler(dict(CAM), ev("away_from_desk", zone=DESK, threshold=120), UPLOAD, None)
    run(h, 0, 90, lambda t: [seated(1)])
    run(h, 90, 150, lambda t: [])
    assert run(h, 150, 400, lambda t: [seated(3)]) == []


def phone_at(x, y, conf=0.7):
    return Track(100, "cell phone", conf, (x - 0.02, y - 0.02, x + 0.02, y + 0.02), conf, 5)


def test_phone_triggers_immediately_and_once_per_use():
    h = PhoneHandler(CAM, ev("mobile_phone_usage", cooldownSeconds=0), UPLOAD, None)
    # phone in the hand, seen on every other frame (detections flicker)
    use = lambda t: [seated(1), *([phone_at(0.5, 0.45)] if int(t * 10) % 2 == 0 else [])]
    out = run(h, 0, 0.5, use, step=0.1)
    assert out == []                                       # < 0.6 s of evidence: not yet
    out = run(h, 0.5, 0.8, use, step=0.1)
    assert len(out) == 1 and out[0].snapshot and out[0].details["phase"] == "started"   # within ~0.6 s
    assert out[0].boxes[0][1].startswith("on phone") and out[0].boxes[1][1] == "phone"
    assert out[0].confidence == 0.7 and h.state(0.8)[0]["onPhone"]
    assert run(h, 0.8, 30, use, step=0.1) == []           # same use: no second alert without a cooldown
    assert run(h, 30, 34, lambda t: [seated(1)], step=0.1) == []   # short gap: still the same use
    assert run(h, 34, 36, use, step=0.1) == []
    run(h, 36, 45, lambda t: [seated(1)], step=0.1)        # put away for > 6 s: use over
    assert h.state(45) == []
    assert len(run(h, 45, 47, use, step=0.1)) == 1         # a new use alerts again


def test_phone_ongoing_use_reports_each_cooldown():
    h = PhoneHandler(CAM, ev("mobile_phone_usage", cooldownSeconds=60), UPLOAD, None)
    out = run(h, 0, 200, lambda t: [seated(1), phone_at(0.5, 0.45)], step=0.5)
    assert [r.details["phase"] for r in out] == ["started", "ongoing", "ongoing", "ongoing"]
    assert all(55 <= r.value <= 61 for r in out[1:])


def test_phone_needs_a_confident_detection_and_a_holder():
    h = PhoneHandler(CAM, ev("mobile_phone_usage"), UPLOAD, None)
    out = run(h, 0, 10, lambda t: [seated(1, x=0.2), phone_at(0.9, 0.9)], step=0.2)   # phone on another desk
    assert out == []
    h2 = PhoneHandler(CAM, ev("mobile_phone_usage"), UPLOAD, None)
    out = run(h2, 0, 10, lambda t: [seated(1), phone_at(0.5, 0.45, conf=0.35)], step=0.2)   # only weak hits
    assert out == []
    h3 = PhoneHandler(CAM, ev("mobile_phone_usage"), UPLOAD, None)
    out = run(h3, 0, 0.1, lambda t: [seated(1), phone_at(0.5, 0.45)], step=0.1)    # one stray frame
    out += run(h3, 0.1, 10, lambda t: [seated(1)], step=0.1)
    assert out == []


def test_every_handler_keeps_the_schedule_check():
    """No handler may shadow Handler.active() (the engine calls it before every frame and tick)."""
    for code, cls in EVENT_HANDLERS.items():
        h = cls(CAM, ev(code, zone=DESK, threshold=5), UPLOAD, "Africa/Johannesburg")
        assert callable(h.active) and h.active(1_800_000_000.0) is True, code


def test_phone_touched_by_wrist_or_at_face():
    import numpy as np
    from vision.engine.pose import phone_touched
    kp = np.zeros((17, 3), np.float32)
    kp[0] = (100, 60, 0.9)                    # nose
    kp[9] = (80, 300, 0.9)                    # left wrist
    kp[10] = (200, 310, 0.9)                  # right wrist
    assert phone_touched(kp, (190, 290, 230, 330), 400)[0]            # in the right hand
    assert not phone_touched(kp, (330, 380, 370, 400), 400)[0]        # on the desk, away from both hands
    kp[10] = (150, 160, 0.9)                  # phone held up in front of the chin
    assert phone_touched(kp, (140, 120, 170, 170), 400) == (True, "hand")
    kp[3] = (150, 70, 0.9)                    # left ear; phone at the ear, wrist a bit lower: a call
    kp[10] = (165, 150, 0.9)
    assert phone_touched(kp, (145, 50, 165, 90), 400) == (True, "call")
    kp[10] = (110, 70, 0.9)                   # hand at the glasses: the "phone" covers the nose
    assert phone_touched(kp, (85, 45, 125, 75), 400) == (False, "at the eyes (glasses?)")
    kp[:, 2] = 0.1                            # no visible keypoints: never "touched"
    assert not phone_touched(kp, (190, 290, 230, 330), 400)[0]


def test_phone_from_scan_counts_for_its_holder():
    h = PhoneHandler(CAM, ev("mobile_phone_usage", cooldownSeconds=0), UPLOAD, None)
    other = seated(2, x=0.8)
    # the scan linked the phone to person 1 even though it lies inside person 2's box
    ph = lambda: Track(0, "cell phone", 0.7, (0.78, 0.4, 0.8, 0.42), 0.7, 1, holder=1)
    out = run(h, 0, 2, lambda t: [seated(1), other, ph()], step=0.1)
    assert len(out) == 1 and out[0].details["trackId"] == 1
    h2 = PhoneHandler(CAM, ev("mobile_phone_usage"), UPLOAD, None)
    desk = lambda t: [seated(1), Track(0, "phone on desk", 0.9, (0.45, 0.4, 0.5, 0.42), 0.9, 1)]
    assert run(h2, 0, 5, desk, step=0.1) == []              # a phone lying on the desk never counts


def test_main_stream_url():
    from vision.engine.streams import main_stream_url
    assert main_stream_url("rtsps://u:p@h:554/video/live?channel=1&subtype=1") == "rtsps://u:p@h:554/video/live?channel=1&subtype=0"
    assert main_stream_url("rtsp://u:p@h/Streaming/Channels/102") == "rtsp://u:p@h/Streaming/Channels/101"
    assert main_stream_url("rtsp://h/Streaming/Channels/101") is None and main_stream_url("rtsp://h/live") is None


def test_desk_and_away_share_seats_and_half_hidden_person_keeps_seat():
    cam = {"id": "cam_office"}
    desk = DeskTimeHandler(cam, ev("desk_working_time", zone=DESK, threshold=60), UPLOAD, None)
    away = AwayHandler(cam, ev("away_from_desk", zone=DESK, threshold=120), UPLOAD, None)
    def both(start, end, f):
        t, out = start, []
        while t < end:
            c = FrameCtx("cam_office", t, 1_800_000_000 + t, 704, 480, f(t))
            out += desk.frame(c) + away.frame(c)
            t += 0.5
        return out
    both(0, 90, lambda t: [seated(1)])
    assert desk.seats is away.seats
    both(90, 200, lambda t: [seated(1, conf=0.4)])        # half hidden behind a monitor: confidence drops
    assert away.state(200)[0]["occupied"] and desk.state(200)[0]["occupied"]


def test_empty_chairs():
    cam = {"id": "cam_chairs"}
    desk = DeskTimeHandler(cam, ev("desk_working_time", zone=DESK), UPLOAD, None)
    chair_free = Track(50, "chair", 0.8, (0.7, 0.5, 0.8, 0.8), 0.8, 10)
    chair_used = Track(51, "chair", 0.8, (0.45, 0.5, 0.55, 0.8), 0.8, 10)
    desk.frame(FrameCtx("cam_chairs", 1.0, 1e9, 704, 480, [seated(1), chair_free, chair_used]))
    assert [c.id for c in desk.seats.empty_chairs] == [50]
    assert desk.live_overlay()["track_text"][50] == ("empty", "blue")


def test_resting_phone_is_not_use_until_picked_up():
    from vision.engine.core import RESTING_SEC, Engine
    eng = Engine(SimpleNamespace(), None, None, None)
    rt = SimpleNamespace(resting=[])
    box = (0.10, 0.80, 0.12, 0.82)
    assert eng._resting_phone(rt, box, touched=False, now=0) is False          # first seen, no hand on it
    assert eng._resting_phone(rt, box, touched=True, now=3) is False           # a hand next to it, not long yet
    assert eng._resting_phone(rt, box, touched=True, now=RESTING_SEC + 1) is True   # lying still: resting
    moved = (0.10, 0.70, 0.12, 0.72)
    assert eng._resting_phone(rt, moved, touched=True, now=RESTING_SEC + 2) is False   # picked up: counts again
    held = SimpleNamespace(resting=[])
    for s in range(0, 30, 2):                                                   # held in the hand the whole time
        d = 0.004 if s % 4 else 0.0                                             # (it jiggles a little)
        assert eng._resting_phone(held, (0.10 + d, 0.80, 0.12 + d, 0.82), touched=True, now=s) is False


# --- Claude second opinion ------------------------------------------------------------------------------
class FakeClaude:
    model = "claude-opus-5-5"

    def __init__(self, verdict=None, fail=False, audit=None):
        self.verdict, self.fail, self._audit, self.calls = verdict, fail, audit, []
        self.stats = {}

    def verify(self, code, frame, box):
        self.calls.append((code, box))
        if self.fail:
            raise RuntimeError("Connection error.")
        return self.verdict


def claude_engine(claude, tmp_path):
    from vision.engine.core import Engine
    eng = Engine(SimpleNamespace(claude_verify=True, claude_audit_seconds=60), None, None, Spool(tmp_path))
    eng.claude = claude
    return eng


def phone_alert(h):
    from vision.engine.handlers import Result
    return Result("mobile_phone_usage", 3, 0.7, {"trackId": 1}, snapshot=True, boxes=[((0.4, 0.2, 0.6, 0.7), "on phone 3s")])


def test_claude_rejection_drops_alert_and_tells_handler(tmp_path):
    import numpy as np
    eng = claude_engine(FakeClaude({"confirmed": False, "confidence": 0.9, "reason": "Holding a mouse."}), tmp_path)
    h = PhoneHandler(CAM, ev("mobile_phone_usage", cooldownSeconds=0), UPLOAD, None)
    h.using[1] = {"start_now": 0}
    frame = np.zeros((90, 160, 3), np.uint8)
    eng.emit("cam_1", h, phone_alert(h), frame)
    assert eng.claude_queue.qsize() == 1 and eng.spool.stats()["items"] == 0      # waits for the verdict
    eng._claude_verify_one(*eng.claude_queue.get())
    assert eng.spool.stats()["items"] == 0 and eng.claude_counts["rejected"] == 1
    assert 1 not in h.using and 1 in h.muted


def test_claude_confirmation_and_outage(tmp_path):
    import numpy as np
    frame = np.zeros((90, 160, 3), np.uint8)
    h = PhoneHandler(CAM, ev("mobile_phone_usage"), UPLOAD, None)
    eng = claude_engine(FakeClaude({"confirmed": True, "confidence": 0.95, "reason": "Typing on a phone."}), tmp_path / "a")
    eng.emit("cam_1", h, phone_alert(h), frame)
    eng._claude_verify_one(*eng.claude_queue.get())
    sent = eng.spool.batch(10)
    assert len(sent) == 1 and sent[0]["details"]["verifiedBy"] == "claude" and sent[0]["_snapshot"]
    down = claude_engine(FakeClaude(fail=True), tmp_path / "b")                   # no internet: local decision stands
    down.emit("cam_1", h, phone_alert(h), frame)
    down._claude_verify_one(*down.claude_queue.get())
    assert down.spool.batch(10)[0]["details"]["verifiedBy"] == "local (Claude unavailable)"


def test_claude_scene_check_counts_and_phone_users(tmp_path):
    eng = claude_engine(FakeClaude(), tmp_path)
    hc = HeadCountHandler(CAM, ev("head_count"), UPLOAD, None)
    ph = PhoneHandler(CAM, ev("mobile_phone_usage"), UPLOAD, None)
    rt = SimpleNamespace(handlers=[hc, ph], last_tracks=[seated(1, x=0.3), seated(2, x=0.7)])
    audit = {"people_in_frame": 7, "phone_users": [{"box": [650, 250, 750, 650], "confidence": 0.9, "how": "typing"},
                                                     {"box": [100, 100, 150, 150], "confidence": 0.4, "how": "?"}]}
    eng._apply_audit(rt, audit, 60)
    for t in range(12):
        hc.frame(ctx(float(t), [seated(1)]))
    assert hc.tick(12.0, 0, CameraState())[0].value == 7        # Claude's count, not the 1 person tracked here
    assert [e[0] for e in ph.external] == [2]                     # matched to person 2; the unsure one ignored
    out = ph.frame(ctx(1.0, [seated(1, x=0.3), seated(2, x=0.7)]))
    assert len(out) == 1 and out[0].details["verifiedBy"] == "claude-scene-check"


def test_desk_dividers_are_not_chairs():
    import numpy as np
    from vision.engine.core import Engine
    eng = Engine(SimpleNamespace(), None, None, None)
    rt = SimpleNamespace(chair_ok={}, frame_idx=1)
    img = np.full((480, 640, 3), 40, np.uint8)                  # dark grey scene (mesh chairs)
    img[300:360, 100:400] = (30, 110, 240)                      # a wide orange divider panel (BGR)
    img[100:200, 450:520] = (30, 110, 240)                      # an orange panel that is not wide
    chair = Track(1, "chair", 0.8, (0.6, 0.5, 0.7, 0.75), 0.8, 9)          # dark, 64x120 px
    divider = Track(2, "chair", 0.8, (100 / 640, 300 / 480, 400 / 640, 360 / 480), 0.8, 9)   # 300x60: too wide
    panel = Track(3, "chair", 0.8, (450 / 640, 100 / 480, 520 / 640, 200 / 480), 0.8, 9)     # orange
    weak = Track(4, "chair", 0.3, (0.1, 0.1, 0.2, 0.25), 0.3, 9)
    assert [eng._chair_ok(rt, t, img) for t in (chair, divider, panel, weak)] == [True, False, False, False]


def test_chair_map_occupancy():
    import time as _t
    from vision.engine.core import Engine
    eng = Engine(SimpleNamespace(), None, None, None)
    rt = SimpleNamespace(handlers=[], chair_map=[], chair_map_until=0.0, last_tracks=[], survey=None)
    assert eng.chairs_now(rt) is None                                     # no Claude check yet
    eng._apply_audit(rt, {"people_in_frame": 1, "phone_users": [], "chairs": [
        {"box": [100, 400, 200, 600], "occupied": False},                 # empty
        {"box": [400, 400, 500, 600], "occupied": True},                  # someone hidden behind a monitor
        {"box": [700, 400, 800, 600], "occupied": False},                 # someone sits down after the check
        {"box": [900, 900, 900, 950], "occupied": False}]}, 60)           # broken box: ignored
    rt.last_tracks = [Track(5, "person", 0.8, (0.68, 0.3, 0.82, 0.62), 0.8, 9)]
    assert [o for _, o in eng.chairs_now(rt)] == [False, True, True]
    rt.chair_map_until = _t.monotonic() - 1                               # too old: not used
    assert eng.chairs_now(rt) is None


def test_chair_map_snaps_to_local_chairs_and_dedupes():
    import time as _t
    from vision.engine.core import Engine
    eng = Engine(SimpleNamespace(), None, None, None)
    rt = SimpleNamespace(handlers=[], chair_map=[], chair_map_until=0.0, last_tracks=[], survey=None)
    eng._apply_audit(rt, {"people_in_frame": 1, "phone_users": [], "chairs": [
        {"box": [100, 420, 210, 620], "occupied": False},        # a bit off the real chair
        {"box": [105, 400, 205, 600], "occupied": False},        # the same chair listed twice
        {"box": [600, 400, 700, 600], "occupied": False}]}, 60)
    rt.survey = {"at": _t.monotonic(), "chairs": [((0.1, 0.4, 0.2, 0.6), 0.8)],
                 "people": [((0.58, 0.3, 0.72, 0.62), 0.5)]}     # a half-hidden person the tracker missed
    chairs = eng.chairs_now(rt)
    assert len(chairs) == 2 and chairs[0] == ((0.1, 0.4, 0.2, 0.6), False) and chairs[1][1] is True


def test_tiled_detection_merges_halves():
    import numpy as np
    from vision.detector import Detections
    from vision.engine.core import Engine

    class Det:
        def __init__(self):
            self.calls = []

        def detect(self, img, conf, classes):
            self.calls.append(img.shape[1])
            x = 900 - (1920 - 1056) if len(self.calls) == 2 else 900   # the same person seen by both halves
            return Detections(np.array([[x, 100, x + 100, 400], [50, 50, 90, 120]], np.float32),
                              np.array([0.8, 0.6], np.float32), np.array([0, 56], np.float32))

    eng = Engine(SimpleNamespace(), None, Det(), None)
    d = eng._detect_tiled(np.zeros((1080, 1920, 3), np.uint8), None)
    assert eng.detector.calls == [1056, 1056]
    people = d.xyxy[d.cls == 0]
    assert len(people) == 1 and people[0][0] == 900           # border person merged, in frame coordinates
    assert len(d.xyxy[d.cls == 56]) == 2                       # two different chairs (one per half) kept
    small = Engine(SimpleNamespace(), None, Det(), None)._detect_tiled(np.zeros((480, 704, 3), np.uint8), None)
    assert len(small) == 2                                     # narrow frames: one whole-frame pass


def test_chair_occupied_by_person_sitting_above_it():
    from vision.engine.core import _covered
    chair = (0.42, 0.76, 0.60, 0.99)
    assert _covered(chair, [(0.41, 0.44, 0.62, 0.77)])        # seated: box ends at the desk, just above the seat
    assert not _covered(chair, [(0.41, 0.20, 0.62, 0.55)])    # someone standing further back, above the chair
    assert not _covered(chair, [(0.70, 0.44, 0.90, 0.77)])    # a neighbour beside it


def test_chair_lifecycle_sit_leave_timer_alert(tmp_path):
    from vision.engine.core import Engine
    eng = Engine(SimpleNamespace(), None, None, Spool(tmp_path))
    away = AwayHandler(dict(CAM), ev("away_from_desk", threshold=120), UPLOAD, None)
    rt = SimpleNamespace(id="cam_1", handlers=[away], chair_states=[], chair_seq=0, stream=None, cfg={"name": "tracker"})
    sitting = {"v": False}
    used, spare = (0.40, 0.60, 0.50, 0.80), (0.70, 0.60, 0.80, 0.80)
    eng.chairs_now = lambda r: [(used, sitting["v"]), (spare, False)]
    def run_s(a, b):
        for s in range(a, b):
            eng._update_chairs(rt, float(s), 1_800_000_000.0 + s)
    run_s(0, 2)
    assert [c["occupied"] for c in rt.chair_states] == [False, False] and away.state(2) == []   # both empty chairs
    sitting["v"] = True
    run_s(2, 4)
    assert not rt.chair_states[0]["occupied"]                     # 2 s on it: not yet "sat down"
    run_s(4, 60)
    assert rt.chair_states[0]["occupied"] and away.state(60)[0]["occupied"]
    sitting["v"] = False
    run_s(60, 61)
    assert rt.chair_states[0]["occupied"]                         # 1 s up: a stretch, still seated
    run_s(61, 100)
    st = away.state(100)[0]
    assert not st["occupied"] and 38 <= st["awaySec"] <= 41 and st["remainingSec"] <= 82   # left at 60 s
    assert eng.spool.stats()["items"] == 0
    run_s(100, 200)
    sent = eng.spool.batch(10)
    assert len(sent) == 1 and sent[0]["eventCode"] == "away_from_desk" and sent[0]["value"] >= 120
    assert away.state(200)[0]["alerted"]
    sitting["v"] = True
    run_s(200, 205)
    assert rt.chair_states[0]["occupied"] and rt.chair_states[0]["left_at"] is None
    assert not rt.chair_states[1]["ever"]                         # the spare chair stays an "empty chair"


def test_scene_check_does_not_repeat_a_use_that_just_ended():
    h = PhoneHandler(CAM, ev("mobile_phone_usage", cooldownSeconds=60), UPLOAD, None)
    use = lambda t: [seated(1), phone_at(0.5, 0.45)]
    assert len(run(h, 0, 2, use, step=0.1)) == 1                       # local alert
    run(h, 2, 10, lambda t: [seated(1)], step=0.1)                      # phone put away: the use ends
    h.external_use(1, seated(1).box, 0.85, "holding phone")             # the scene check saw the same use
    assert h.frame(ctx(12.0, [seated(1)])) == []
    h.external_use(1, seated(1).box, 0.85, "holding phone")             # much later: a new use
    assert len(h.frame(ctx(200.0, [seated(1)]))) == 1


def test_away_duplicate_seat_under_a_seated_person_is_dropped():
    h = AwayHandler(dict(CAM), ev("away_from_desk", zone=DESK, threshold=120), UPLOAD, None)
    run(h, 0, 90, lambda t: [seated(1)])
    seats = h.seats.seats
    # a stale copy of the same desk (left "away" a few seconds ago) whose centre is inside the seated person
    seats.append(dict(seats[0], id="seat-99", occupied=False, empty_since=85.0, x=seats[0]["x"] + 0.03))
    h.desks.add("seat-99")
    run(h, 90, 91, lambda t: [seated(1)])
    assert [s["id"] for s in h.seats.seats] == ["seat-1"]
    assert h.live_overlay()["notes"] == []


def test_away_note_carries_the_seat_box():
    h = AwayHandler(dict(CAM), ev("away_from_desk", zone=DESK, threshold=120), UPLOAD, None)
    run(h, 0, 90, lambda t: [seated(1)])
    run(h, 90, 100, lambda t: [])
    (text, _, tone, box), = h.live_overlay()["notes"]
    assert text.startswith("away ") and tone == "red" and box[0] < 0.5 < box[2] and box[1] < 0.45 < box[3]


def test_tracker_shows_a_clear_new_person_on_the_first_detection():
    import numpy as np
    from vision.detector import Detections
    from vision.tracking import make_tracker, run_tracker

    def det(conf):
        return Detections(np.array([[100, 100, 200, 300]], np.float32), np.array([conf], np.float32),
                          np.zeros(1, np.float32))
    assert run_tracker(make_tracker(0.4, 30), det(0.3)) == []            # weak: nothing yet
    tr = make_tracker(0.4, 30)
    run_tracker(tr, det(0.9))                                             # first frame of a tracker is special
    run_tracker(tr, Detections.empty())
    obs = run_tracker(tr, Detections(np.array([[600, 100, 700, 300]], np.float32), np.array([0.9], np.float32),
                                     np.zeros(1, np.float32)))
    assert any(o.xyxy[0] >= 590 for o in obs)                            # new person boxed at once
    tr2 = make_tracker(0.4, 30)
    run_tracker(tr2, det(0.9))
    obs = run_tracker(tr2, Detections(np.array([[600, 100, 700, 300]], np.float32), np.array([0.5], np.float32),
                                      np.zeros(1, np.float32)), instant_conf=0.6)
    assert not any(o.xyxy[0] >= 590 for o in obs)                        # unclear: waits for a second detection


def test_overlay_skips_unlabelled_chairs():
    import numpy as np
    from vision.engine.overlay import draw_live
    img = np.zeros((360, 640, 3), np.uint8)
    draw_live(img, [Track(5, "chair", 0.9, (0.1, 0.1, 0.4, 0.4), 0.9, 5)])
    assert img.sum() == 0
    draw_live(img, [Track(5, "chair", 0.9, (0.1, 0.1, 0.4, 0.4), 0.9, 5)], track_text={5: ("empty", "blue")})
    assert img.sum() > 0



def test_phone_in_the_palm_counts_and_a_hair_clip_at_the_ear_does_not():
    import numpy as np
    from vision.engine.pose import phone_touched
    kp = np.zeros((17, 3), np.float32)
    kp[9] = (200, 300, 0.9)                                      # wrist
    assert phone_touched(kp, (205, 318, 230, 360), 400)[0]       # phone in the fingers, ~20 px past the wrist
    kp[9] = (100, 330, 0.9)
    kp[3] = (150, 70, 0.9)                                       # ear; a clip behind it, hands far down
    assert not phone_touched(kp, (160, 60, 180, 80), 400)[0]


def test_lookalikes_are_not_phones():
    import numpy as np
    from vision.detector import Detections
    from vision.engine.core import _drop_lookalikes
    d = Detections(np.array([[10, 10, 40, 60], [12, 11, 41, 62], [100, 100, 120, 140]], np.float32),
                   np.array([0.5, 0.7, 0.6], np.float32), np.array([67, 41, 67], np.float32))   # phone, cup, phone
    out = _drop_lookalikes(d, [67])
    assert len(out) == 1 and out.xyxy[0][0] == 100


def test_phone_near_the_hand_needs_movement():
    import numpy as np
    from types import SimpleNamespace
    from vision.engine.core import _phone_moved
    from vision.engine.pose import phone_touched
    kp = np.zeros((17, 3), np.float32)
    kp[9] = (200, 300, 0.9)
    assert phone_touched(kp, (226, 300, 246, 330), 400) == (True, "near hand")   # 26 px away: a hand's length
    kp[9] = (200, 300, 0.4)
    assert not phone_touched(kp, (226, 300, 246, 330), 400)[0]                  # wrist only guessed
    rt = SimpleNamespace(phone_pos={})
    assert not _phone_moved(rt, 1, (0.5, 0.5, 0.52, 0.54))                       # first sight
    assert not _phone_moved(rt, 1, (0.501, 0.5, 0.521, 0.54))                    # lying still
    assert _phone_moved(rt, 1, (0.51, 0.51, 0.53, 0.55))                         # picked up / handled


def test_a_phone_lying_still_beside_a_typing_hand_becomes_resting(monkeypatch):
    from types import SimpleNamespace
    import vision.engine.core as core
    clock = [100.0]
    monkeypatch.setattr(core.time, "monotonic", lambda: clock[0])
    rt = SimpleNamespace(resting=[])
    eng = core.Engine.__new__(core.Engine)
    box = (0.50, 0.50, 0.52, 0.54)
    results = []
    for i in range(10):                      # touched ("hand" beside it) every second, never moving
        clock[0] = 100.0 + i
        results.append(eng._resting_phone(rt, box, True, clock[0]))
    assert results[:6] == [False] * 6 and results[-1] is True
    rt2 = SimpleNamespace(resting=[])         # held in the hand: jiggles a little every second
    out = []
    for i in range(10):
        d = 0.008 if i % 2 else 0.0
        out.append(eng._resting_phone(rt2, (0.50 + d, 0.50, 0.52 + d, 0.54), True, 100.0 + i))
    assert not any(out)


def test_fire_alerts_within_a_second_and_repeats_after_cooldown():
    from vision.engine.handlers import FireHandler, set_fire_ready
    set_fire_ready(True)
    try:
        h = FireHandler(dict(CAM), {"code": "fire_smoke", "kind": "alert", "settings": {}}, UPLOAD, None)
        flame = lambda conf=0.6: Track(0, "fire", conf, (0.40, 0.60, 0.43, 0.65), conf, 1)
        assert run(h, 0, 0.5, lambda t: [seated(1), flame()]) == []              # one sighting: not yet
        out = run(h, 0.5, 1.0, lambda t: [seated(1), flame()])
        assert len(out) == 1 and out[0].snapshot and out[0].boxes[0][1].startswith("FIRE")
        assert out[0].details["kind"] == "fire"
        assert run(h, 1.0, 50, lambda t: [flame()]) == []                         # same fire, within cooldown
        assert len(run(h, 50, 62, lambda t: [flame()])) == 1                      # still burning: reported again
        assert run(h, 0, 5, lambda t: [flame(0.3)]) == []                          # weak: below 0.45
        s = FireHandler(dict(CAM), {"code": "smoke_detected", "kind": "alert", "settings": {}}, UPLOAD, None)
        assert run(s, 0, 3, lambda t: [flame()]) == []                            # smoke event ignores flames
    finally:
        set_fire_ready(False)


def test_fire_codes_need_the_fire_model():
    from vision.engine.handlers import set_fire_ready
    set_fire_ready(False)
    assert "fire" in unsupported_reason("fire_smoke")
    set_fire_ready(True)
    assert unsupported_reason("fire_smoke") is None and unsupported_reason("smoke_detected") is None
    set_fire_ready(False)


def test_stream_address_override(tmp_path):
    from vision.engine.config_sync import apply_stream_overrides
    p = tmp_path / "o.json"
    p.write_text(json.dumps({"cam_2": {"from": "192.168.168.87", "to": "192.168.168.33"}}))
    eff = {"cameras": [{"id": "cam_2", "streamUrl": "rtsp://u:p@192.168.168.87:554/cam/realmonitor?ch=1"},
                       {"id": "cam_1", "streamUrl": "rtsp://u:p@192.168.168.87:554/x"},
                       {"id": "cam_3", "streamUrl": "rtsp://192.168.168.871/x"}]}
    assert apply_stream_overrides(eff, p) == [{"camera": "cam_2", "from": "192.168.168.87", "to": "192.168.168.33"}]
    assert eff["cameras"][0]["streamUrl"] == "rtsp://u:p@192.168.168.33:554/cam/realmonitor?ch=1"
    assert eff["cameras"][1]["streamUrl"].endswith("@192.168.168.87:554/x")      # other cameras untouched
    upd = {"cameras": [{"id": "cam_2", "streamUrl": "rtsp://u:p@192.168.168.33:554/x"}]}   # portal fixed
    assert apply_stream_overrides(upd, p) == [] and apply_stream_overrides(upd, tmp_path / "none.json") == []
