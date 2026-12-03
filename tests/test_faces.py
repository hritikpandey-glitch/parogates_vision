"""Employee recognition: identity voting / locking / switching / unknown / body re-ID, the face list sync, event
details and the face handlers. No GPU needed (models are faked)."""
import hashlib
import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from vision.engine.core import CameraRuntime, Engine
from vision.engine.edge import EdgeClient
from vision.engine.face_gallery import FaceGallery
from vision.engine.face_models import ARCFACE_TEMPLATE, decode_scrfd, similarity_transform, yaw_deg
from vision.engine.face_worker import face_crop_box, pick_face
from vision.engine.handlers import (AttendanceHandler, FrameCtx, Result, Track, UnknownPersonHandler,
                                    set_face_ready, unsupported_reason)
from vision.engine.identity import IdentityTracker, LostRegistry

PEOPLE = {"emp_a": {"code": "EMP-1", "name": "Alice A"}, "emp_b": {"code": "EMP-2", "name": "Bongani B"}}


def person(tid, x=0.3, y=0.2, w=0.1, h=0.5, conf=0.9):
    return Track(tid, "person", conf, (x, y, x + w, y + h), conf, 10)


def tracker(registry=None, camera="cam_1", floor="ground"):
    return IdentityTracker(camera, floor, registry or LostRegistry(), people=PEOPLE.get)


def face(ft, tid, t, emp, best, second=0.1, px=100, yaw=5):
    ft.observe_face(tid, t, emp, best, second, px, yaw)


# --- identity ---------------------------------------------------------------------------------------------
def test_one_clear_match_names_at_once_two_ordinary_matches_within_six_seconds():
    ft = tracker()
    ft.update_tracks(0.0, [person(1), person(2, x=0.6)])
    face(ft, 2, 0.0, "emp_b", 0.62)                      # one clear match: named immediately
    assert ft.identity(2)["employeeId"] == "emp_b"
    face(ft, 1, 0.0, "emp_a", 0.5)
    assert ft.identity(1) is None                        # an ordinary match: needs a second one
    face(ft, 1, 4.0, "emp_a", 0.48)
    i = ft.identity(1)
    assert i["employeeId"] == "emp_a" and i["employeeCode"] == "EMP-1" and i["via"] == "face"
    assert i["trackId"] == 1 and 0.48 <= i["faceScore"] <= 0.5
    assert "name" not in i                               # never a name in event details
    assert ft.labels()[1] == ("Alice A · EMP-1", "green")


def test_votes_outside_the_window_margin_and_threshold_do_not_lock():
    ft = tracker()
    ft.update_tracks(0.0, [person(1), person(2, x=0.6), person(3, x=0.8)])
    for t in (0.0, 7.0, 14.0):                           # ordinary matches, but never 2 within 6 s
        face(ft, 1, t, "emp_a", 0.5)
    for t in (0.0, 0.3, 0.6):                            # too close to the second-best employee
        face(ft, 2, t, "emp_a", 0.6, second=0.55)
    for t in (0.0, 0.3, 0.6):                            # below 0.45
        face(ft, 3, t, "emp_a", 0.44)
    assert ft.identity(1) is None and ft.identity(2) is None and ft.identity(3) is None


def test_locked_identity_switches_only_after_three_strong_matches_in_a_row():
    ft = tracker()
    ft.update_tracks(0.0, [person(1)])
    for t in (0.0, 0.2, 0.4):
        face(ft, 1, t, "emp_a", 0.6)
    face(ft, 1, 10, "emp_b", 0.6)
    face(ft, 1, 20, "emp_b", 0.6)
    face(ft, 1, 30, "emp_a", 0.6)                        # breaks the run
    face(ft, 1, 40, "emp_b", 0.6)
    face(ft, 1, 50, "emp_b", 0.48)                       # under 0.50: breaks the run too
    assert ft.identity(1)["employeeId"] == "emp_a"
    for t in (60, 70, 80):
        face(ft, 1, t, "emp_b", 0.6)
    assert ft.identity(1)["employeeId"] == "emp_b"


def test_one_employee_one_track_higher_score_wins():
    ft = tracker()
    ft.update_tracks(0.0, [person(1), person(2, x=0.6)])
    for t in (0.0, 0.2, 0.4):
        face(ft, 1, t, "emp_a", 0.5)
    for t in (0.0, 0.2, 0.4):
        face(ft, 2, t, "emp_a", 0.7)
    assert ft.identity(1) is None and ft.identity(2)["employeeId"] == "emp_a"
    for t in (1.0, 1.2, 1.4):                            # the loser can't take them back right away
        face(ft, 1, t, "emp_a", 0.9)
    assert ft.identity(1) is None and ft.identity(2)["employeeId"] == "emp_a"


def test_unknown_needs_three_good_checks_and_no_match():
    ft = tracker()
    ft.update_tracks(0.0, [person(1), person(2, x=0.6), person(3, x=0.8)])
    for t in (0.0, 0.5, 1.0):
        face(ft, 1, t, "emp_a", 0.2)                     # no match, face 100 px
        face(ft, 2, t, "emp_a", 0.2, px=60)              # faces under 80 px don't decide "unknown"
    face(ft, 3, 0.0, "emp_a", 0.5)                       # matched once -> never "unknown"
    for t in (0.5, 1.0, 1.5):
        face(ft, 3, t, "emp_a", 0.2)
    assert ft.state(1).unknown and not ft.state(2).unknown and not ft.state(3).unknown
    assert ft.labels() == {1: ("Unknown", "amber")}
    assert ft.identity(1) is None


def test_half_profile_faces_are_ignored():
    ft = tracker()
    ft.update_tracks(0.0, [person(1)])
    for t in (0.0, 0.3, 0.6, 0.9):
        face(ft, 1, t, "emp_a", 0.9, yaw=60)
    assert ft.identity(1) is None and not ft.state(1).unknown


def _identified(ft, tid, emp="emp_a", t0=0.0, box=None):
    ft.update_tracks(t0, [box or person(tid)])
    for t in (t0, t0 + 0.2, t0 + 0.4):
        face(ft, tid, t, emp, 0.6)
    ft.observe_body(tid, t0 + 0.5, np.eye(512, dtype=np.float32)[0])


def test_body_reid_restores_identity_on_the_same_camera_within_30s():
    ft = tracker()
    _identified(ft, 1)
    ft.update_tracks(5.0, [])                            # track 1 gone for > 4 s -> ended
    assert 1 not in ft.tracks and ft.identity(1)["employeeId"] == "emp_a"   # late events still get it
    ft.update_tracks(10.0, [person(7, x=0.35)])
    assert ft.need_body(7, 10.0) == "restore"
    ft.observe_body(7, 10.0, np.eye(512, dtype=np.float32)[0])
    i = ft.identity(7)
    assert i["employeeId"] == "emp_a" and i["via"] == "body"
    assert ft.labels()[7] == ("~Alice A · EMP-1", "green")


def test_body_reid_rejects_far_positions_late_tracks_and_other_people():
    v = np.eye(512, dtype=np.float32)
    ft = tracker()
    _identified(ft, 1)
    ft.update_tracks(5.0, [])
    ft.update_tracks(6.0, [person(8, x=0.9)])            # far from where track 1 ended
    assert ft.need_body(8, 6.0) is None
    ft.update_tracks(6.5, [person(9, x=0.31)])
    ft.observe_body(9, 6.5, v[1])                        # someone else's body
    assert ft.identity(9) is None
    ft2 = tracker()
    _identified(ft2, 1)
    ft2.update_tracks(5.0, [])
    ft2.update_tracks(40.0, [person(10, x=0.5)])         # > 30 s after it ended, not at the same seat
    assert ft2.need_body(10, 40.0) is None
    ft2.update_tracks(41.0, [person(11)])                 # same seat: may still be them (up to 15 min)
    assert ft2.need_body(11, 41.0) == "restore"


def test_body_reid_across_cameras_on_the_same_floor_only():
    reg = LostRegistry()
    a = tracker(reg, "cam_a", "ground")
    _identified(a, 1)
    a.update_tracks(5.0, [])
    other_floor = tracker(reg, "cam_c", "first")
    other_floor.update_tracks(20.0, [person(3, x=0.8)])
    assert other_floor.need_body(3, 20.0) is None
    b = tracker(reg, "cam_b", "ground")
    b.update_tracks(20.0, [person(4, x=0.8)])            # positions aren't comparable across cameras
    b.observe_body(4, 20.0, np.eye(512, dtype=np.float32)[0])
    assert b.identity(4)["employeeId"] == "emp_a" and b.identity(4)["via"] == "body"


def test_face_overrides_a_body_identity():
    ft = tracker()
    _identified(ft, 1)
    ft.update_tracks(5.0, [])
    ft.update_tracks(10.0, [person(7, x=0.35)])
    ft.observe_body(7, 10.0, np.eye(512, dtype=np.float32)[0])
    assert ft.need_face(7, 10.3)                         # body identities keep checking faces fast
    for t in (10.3, 10.5, 10.7):
        face(ft, 7, t, "emp_b", 0.6)
    assert ft.identity(7)["employeeId"] == "emp_b" and ft.identity(7)["via"] == "face"


def test_purge_forgets_removed_people_everywhere():
    ft = tracker()
    _identified(ft, 1)
    _identified(ft, 2, "emp_b", box=person(2, x=0.7))
    ft.purge({"emp_b"})
    assert ft.identity(1) is None and ft.identity(2)["employeeId"] == "emp_b"
    for t in (1.0, 1.5, 2.0):                            # now unrecognised: becomes Unknown like anyone else
        face(ft, 1, t, None, 0.0)
    assert ft.state(1).unknown


def test_check_rates():
    ft = tracker()
    ft.update_tracks(0.0, [person(1)])
    assert ft.need_face(1, 0.0)
    ft.mark_checked(1, 0.0)
    assert not ft.need_face(1, 0.1) and ft.need_face(1, 0.2)          # 5 per second while unknown
    for t in (0.2, 0.4, 0.6):
        face(ft, 1, t, "emp_a", 0.6)
    assert not ft.need_face(1, 5.0) and ft.need_face(1, 10.6)         # identified: every 10 s


# --- gallery ------------------------------------------------------------------------------------------
class FakeModels:
    """A photo's bytes say what it shows: b"face:<i>" -> print e_i, anything else -> rejected."""

    def photo_print(self, img):
        return None, "no face found", {}


class Edge:
    def __init__(self, listing, photos):
        self.listing, self.photos, self.calls = listing, photos, []

    def get(self, path, headers=None, **kw):
        self.calls.append((path, headers or {}))
        if headers and headers.get("If-None-Match") == f'"{self.listing["version"]}"':
            return 304, None, {}
        return 200, self.listing, {}

    def get_bytes(self, url, **kw):
        self.calls.append((url, {}))
        return self.photos[url]


def _listing(version, people):
    return {"version": version, "people": [
        {"employeeId": e, "code": PEOPLE[e]["code"], "name": PEOPLE[e]["name"], "department": "Finance",
         "designation": "x", "faces": [{"id": fid, "checksum": hashlib.sha256(raw).hexdigest(),
                                        "url": f"/edge/faces/{fid}"} for fid, raw in faces]}
        for e, faces in people.items()]}


@pytest.fixture
def gallery(tmp_path, monkeypatch):
    import cv2
    vecs = np.eye(512, dtype=np.float32)

    def photo_print(img):
        k = int(img[0, 0, 0])
        if k == 0:
            return None, "no face found", {}
        return vecs[k], None, {}

    def imdecode(buf, flag):
        return np.full((4, 4, 3), buf[0], np.uint8)
    monkeypatch.setattr(cv2, "imdecode", imdecode)
    m = FakeModels()
    m.photo_print = photo_print
    return FaceGallery(tmp_path, models=m)


def test_gallery_downloads_matches_rejects_and_reports(gallery):
    lst = _listing("v1", {"emp_a": [("face_1", b"\x01"), ("face_2", b"\x02")], "emp_b": [("face_3", b"\x00")]})
    gallery.edge = Edge(lst, {f"/edge/faces/face_{i}": bytes([v]) for i, v in ((1, 1), (2, 2), (3, 0))})
    assert gallery.sync()
    h = gallery.health()
    assert h == {"version": "v1", "people": 1, "embeddings": 2, "livePrints": 0,
                 "rejected": [{"faceId": "face_3", "reason": "no face found"}]}
    emp, best, second = gallery.match(np.eye(512, dtype=np.float32)[2])
    assert emp == "emp_a" and best == pytest.approx(1.0) and second == 0.0
    assert gallery.person("emp_a")["code"] == "EMP-1"
    assert not gallery.sync()                            # unchanged: 304
    assert gallery.edge.calls[-1][1] == {"If-None-Match": '"v1"'}
    photos = sorted(p.name for p in gallery.photos.iterdir())
    assert len(photos) == 3 and all(oct(p.stat().st_mode)[-3:] == "600" for p in gallery.photos.iterdir())
    meta = json.loads((gallery.dir / "faces.json").read_text())
    assert meta["version"] == "v1" and len(meta["entries"]) == 2


def test_gallery_removal_deletes_photos_and_prints_and_survives_restart(gallery, tmp_path):
    lst = _listing("v1", {"emp_a": [("face_1", b"\x01")], "emp_b": [("face_3", b"\x03")]})
    photos = {"/edge/faces/face_1": b"\x01", "/edge/faces/face_3": b"\x03"}
    gallery.edge = Edge(lst, photos)
    gallery.sync()
    rev = gallery.revision
    assert gallery.employees() == {"emp_a", "emp_b"}
    gallery.edge.listing = _listing("v2", {"emp_b": [("face_3", b"\x03")]})   # recognition off for emp_a
    gallery.sync()
    assert gallery.employees() == {"emp_b"} and gallery.revision > rev
    assert [p.name.split("_")[1] for p in gallery.photos.iterdir()] == ["3"]
    assert gallery.match(np.eye(512, dtype=np.float32)[1])[1] == 0.0
    downloads = [c for c in gallery.edge.calls if c[0].startswith("/edge/faces/")]
    assert len(downloads) == 2                           # face_3 was not downloaded again
    again = FaceGallery(tmp_path, models=gallery.models)
    again.load()
    assert again.employees() == {"emp_b"} and again.version == "v2"
    again.wipe()
    assert again.size() == 0 and not list(again.photos.iterdir()) and not (again.dir / "faces.json").exists()


def test_gallery_without_models_reports_no_version(tmp_path):
    g = FaceGallery(tmp_path, models=None)
    g.edge = Edge(_listing("v1", {"emp_a": [("face_1", b"\x01")]}), {"/edge/faces/face_1": b"\x01"})
    g.sync()
    assert g.health()["version"] is None and g.health()["pending"] == 1


def test_edge_get_bytes_paths_and_errors():
    seen = []

    def handler(req):
        seen.append(str(req.url))
        if req.url.path.endswith("/missing"):
            return httpx.Response(404)
        return httpx.Response(200, content=b"\xff\xd8jpeg", headers={"content-type": "image/jpeg"})

    lic = SimpleNamespace(record={"cloudUrl": "http://cloud"}, device_id="d" * 64, license_key=lambda: "K")
    e = EdgeClient(SimpleNamespace(api_prefix="/api/v1", cloud_base="http://cloud"), lic,
                   transport=httpx.MockTransport(handler))
    assert e.get_bytes("/edge/faces/face_1") == b"\xff\xd8jpeg"
    assert e.get_bytes("/api/v1/edge/faces/face_2") == b"\xff\xd8jpeg"
    assert seen == ["http://cloud/api/v1/edge/faces/face_1", "http://cloud/api/v1/edge/faces/face_2"]
    from vision.engine.edge import EdgeError
    with pytest.raises(EdgeError):
        e.get_bytes("/edge/faces/missing")


# --- events -------------------------------------------------------------------------------------------
def _engine_with_identity():
    eng = Engine(SimpleNamespace(claude_verify=False), None, None, None)
    rt = SimpleNamespace(faces=tracker(), cfg={"name": "Office"})
    eng.cams["cam_1"] = rt
    _identified(rt.faces, 17)
    _identified(rt.faces, 18, "emp_b", box=person(18, x=0.7))
    return eng, rt


def test_events_carry_the_ai_id_not_the_name():
    eng, rt = _engine_with_identity()
    res = Result("mobile_phone_usage", 30, 0.9, {"trackId": 17})
    eng._attach_identity("cam_1", res)
    assert res.details == {"trackId": 17, "employeeId": "emp_a", "employeeCode": "EMP-1",
                           "faceScore": 0.6, "via": "face"}
    g = Result("office_grouping", 4, 0.8, {"trackIds": [17, 18, 99]})
    eng._attach_identity("cam_1", g)
    assert g.details["employeeIds"] == ["emp_a", "emp_b"]
    away = Result("away_from_desk", 1900, 0.8, {"lastTrackId": 18})
    eng._attach_identity("cam_1", away)
    assert away.details["employeeId"] == "emp_b" and "trackId" not in away.details
    nobody = Result("mobile_phone_usage", 30, 0.9, {"trackId": 55})
    eng._attach_identity("cam_1", nobody)
    assert "employeeId" not in nobody.details            # never a guess
    assert "Alice" not in json.dumps([res.details, g.details, away.details])


def _ctx(now, tracks, faces):
    return FrameCtx("cam_1", now, 1000.0 + now, 1920, 1080, tracks, faces=faces)


def test_unknown_person_once_per_track_with_cooldown():
    ft = tracker()
    ft.update_tracks(0.0, [person(1), person(2, x=0.6)])
    for tid in (1, 2):
        for t in (0.0, 0.5, 1.0):
            face(ft, tid, t, None, 0.1)
    h = UnknownPersonHandler({"id": "cam_1"}, {"code": "unknown_person_detected", "settings": {"cooldownSeconds": 60}},
                             {}, None)
    out = h.frame(_ctx(2.0, [person(1), person(2, x=0.6)], ft))
    assert len(out) == 1 and out[0].snapshot and out[0].details["trackId"] in (1, 2)   # second: cooldown
    assert h.frame(_ctx(100.0, [person(1), person(2, x=0.6)], ft)) == []              # once per track


def test_attendance_one_sighting_per_employee():
    ft = tracker()
    _identified(ft, 1)
    h = AttendanceHandler({"id": "cam_1"}, {"code": "employee_attendance", "kind": "count", "settings": {}}, {}, None)
    out = h.frame(_ctx(1.0, [person(1)], ft))
    assert [(r.value, r.details) for r in out] == [(1, {"trackId": 1})]
    assert h.frame(_ctx(2.0, [person(1)], ft)) == []
    _identified(ft, 5, t0=10.0, box=person(5, x=0.31))   # same employee on a new track 10 s later
    assert h.frame(_ctx(11.0, [person(5, x=0.31)], ft)) == []


def test_face_events_need_the_models():
    set_face_ready(False)
    assert "face models" in unsupported_reason("employee_attendance")
    set_face_ready(True)
    try:
        assert unsupported_reason("employee_attendance") is None
        assert unsupported_reason("unknown_person_detected") is None
        rt = CameraRuntime({"id": "c", "events": [{"code": "unknown_person_detected"}]}, {}, None, 8,
                           face_factory=lambda cam: tracker())
        assert rt.faces is not None and not rt.unsupported
        rt2 = CameraRuntime({"id": "c", "events": [{"code": "camera_offline"}]}, {}, None, 8,
                            face_factory=lambda cam: tracker())
        assert rt2.faces is None                         # no office event: no recognition
    finally:
        set_face_ready(False)


# --- geometry -----------------------------------------------------------------------------------------
def test_similarity_transform_recovers_a_known_transform():
    a = np.deg2rad(12)
    m = np.array([[1.7 * np.cos(a), -1.7 * np.sin(a), 30], [1.7 * np.sin(a), 1.7 * np.cos(a), -8]])
    src = np.random.default_rng(0).uniform(0, 100, (5, 2))
    dst = src @ m[:, :2].T + m[:, 2]
    assert np.allclose(similarity_transform(src, dst), m, atol=1e-4)
    assert yaw_deg(ARCFACE_TEMPLATE) < 3
    turned = ARCFACE_TEMPLATE.copy()
    turned[2, 0] += 18                                   # nose far to one side: strongly turned
    assert yaw_deg(turned) > 45


def test_scrfd_decode_and_face_choice():
    size = 320
    outs = []
    for stride in (8, 16, 32):
        n = (size // stride) ** 2 * 2
        sc, bb, kp = np.zeros((n, 1), np.float32), np.ones((n, 4), np.float32), np.zeros((n, 10), np.float32)
        if stride == 16:
            g = size // stride
            i = (5 * g + 10) * 2                         # cell x=10, y=5 -> centre (160, 80)
            sc[i] = 0.9
            bb[i] = [2, 3, 2, 3]                         # x 128..192, y 32..128
            kp[i] = [-1, -1, 1, -1, 0, 0, -1, 1, 1, 1]
        outs += [sc, bb, kp]
    boxes, scores, kps = decode_scrfd(outs[::-1], size)  # output order doesn't matter
    assert boxes.shape == (1, 4) and np.allclose(boxes[0], [128, 32, 192, 128])
    assert np.allclose(kps[0][2], [160, 80]) and scores[0] == pytest.approx(0.9)
    two = np.array([[10, 10, 40, 50], [100, 20, 160, 100]], np.float32)
    assert pick_face(two, np.array([0.9, 0.9]), None, 260) == 1
    x1, y1, x2, y2 = face_crop_box((0.5, 0.2, 0.6, 0.8), 1000, 1000)
    assert (x1, y1, x2, y2) == (490, 140, 610, 530)


# --- auto person IDs ------------------------------------------------------------------------------------
from vision.engine.face_worker import FaceWorker  # noqa: E402
from vision.engine.person_registry import PersonRegistry  # noqa: E402

V = np.eye(512, dtype=np.float32)


def _sample(k, q=100.0):
    return {"emb": V[k], "face": b"\xff\xd8face%d" % k, "body": b"\xff\xd8body", "quality": q,
            "info": {"facePx": 100, "yaw": 3.0, "sharpness": 90.0}}


def test_person_registry_create_match_persist_and_remove(tmp_path):
    reg = PersonRegistry(tmp_path)
    pid = reg.create([_sample(5), _sample(6)], "cam_1", wall=1000.0)
    assert pid.startswith("per_") and len(pid) == 20
    assert reg.match(V[5])[0] == pid and reg.match(V[5])[1] == pytest.approx(1.0)
    folder = tmp_path / "faces" / "persons" / pid
    assert sorted(p.name for p in folder.iterdir()) == ["body.jpg", "face_1.jpg", "face_2.jpg"]
    assert all(oct(p.stat().st_mode)[-3:] == "600" for p in folder.iterdir())
    reg.seen(pid, "cam_2", V[7], b"\xff\xd8new", wall=2000.0)          # a new look: kept as a 3rd print
    assert reg.persons[pid]["faces"] == 3 and reg.persons[pid]["cameras"] == ["cam_1", "cam_2"]
    again = PersonRegistry(tmp_path)
    again.load()
    assert again.ids() == {pid} and again.match(V[7])[0] == pid
    again.apply_face_list({"people": [{"employeeId": "emp_x", "personIds": [pid]}]})   # named in the cloud
    assert again.ids() == set() and not folder.exists()


def test_person_registry_prunes_old_unnamed_people(tmp_path):
    reg = PersonRegistry(tmp_path)
    old = reg.create([_sample(1)], "cam_1", wall=0.0)
    new = reg.create([_sample(2)], "cam_1", wall=40 * 86400.0)
    reg.prune(now=41 * 86400.0)
    assert reg.ids() == {new} and old not in reg.persons


def test_person_upload_payload_and_retry_when_the_cloud_lacks_the_endpoint(tmp_path):
    from vision.engine.edge import EdgeError
    posted = []

    class Edge:
        fail = True

        def post(self, path, body, **kw):
            if self.fail:
                raise EdgeError(404, "Route not found: POST /api/v1/edge/persons")
            posted.append((path, body))
            return 200, {}, {}
    reg = PersonRegistry(tmp_path, edge=Edge())
    pid = reg.create([_sample(1)], "cam_1", wall=1000.0)
    assert reg.upload_once() == 0 and "404" in reg.health()["lastError"] and reg.health()["waitingUpload"] == 1
    reg.edge.fail = False
    assert reg.upload_once() == 1 and reg.health()["waitingUpload"] == 0
    path, body = posted[0]
    p = body["persons"][0]
    assert path == "/persons" and p["personId"] == pid and p["cameraId"] == "cam_1"
    assert p["firstSeenAt"] == "1970-01-01T00:16:40Z" and p["body"] and p["faces"][0]["facePx"] == 100
    assert "name" not in p


def test_person_ids_on_tracks_labels_and_events():
    ft = tracker()
    ft.update_tracks(0.0, [person(1), person(2, x=0.6)])
    assert not ft.observe_person(1, 0.0, "per_aaaa111122223333", 0.6, 0.1, 0.5, 0.08)
    assert ft.observe_person(1, 0.5, "per_aaaa111122223333", 0.6, 0.1, 0.5, 0.08)   # 2 matches -> theirs
    assert not ft.observe_person(2, 0.5, "per_bbbb", 0.49, 0.0, 0.5, 0.08)
    assert ft.who(1) == {"personId": "per_aaaa111122223333", "trackId": 1} and ft.identity(1) is None
    assert ft.labels()[1] == ("per_aaaa11", "amber")
    eng = Engine(SimpleNamespace(claude_verify=False), None, None, None)
    eng.cams["cam_1"] = SimpleNamespace(faces=ft, cfg={})
    r = Result("unknown_person_detected", 1, 0.8, {"trackId": 1})
    eng._attach_identity("cam_1", r)
    assert r.details == {"trackId": 1, "personId": "per_aaaa111122223333"}
    g = Result("office_grouping", 3, 0.8, {"trackIds": [1, 2]})
    eng._attach_identity("cam_1", g)
    assert g.details["personIds"] == ["per_aaaa111122223333"] and "employeeIds" not in g.details
    ft.update_tracks(10.0, [])                            # ended: late events still get the person ID
    assert ft.who(1)["personId"] == "per_aaaa111122223333"
    ft.purge_persons(set())
    assert ft.who(1) is None


def test_face_checks_back_off_when_no_face_is_visible():
    ft = tracker()
    ft.update_tracks(0.0, [person(1)])
    t = 0.0
    for _ in range(5):
        ft.mark_checked(1, t)
        t += 0.2
    assert not ft.need_face(1, t) and ft.need_face(1, t - 0.2 + 1.0)   # back turned: once a second
    ft.mark_checked(1, t, found=True)
    assert ft.need_face(1, t + 0.25)


def test_worker_saves_a_new_person_once_and_recognises_them_later(tmp_path):
    reg = PersonRegistry(tmp_path)
    gallery = SimpleNamespace(match=lambda e: (None, 0.0, 0.0))
    w = FaceWorker(SimpleNamespace(), None, gallery, reg)
    img = np.full((1080, 1920, 3), 120, np.uint8)
    ft = tracker()
    rt = SimpleNamespace(id="cam_1", faces=ft, face_samples={})
    ft.update_tracks(0.0, [person(1)])
    for i, t in enumerate((0.0, 0.5, 1.0)):              # a clear face, 3 times, nobody on any list
        ft.observe_face(1, t, None, 0.0, 0.0, 100, 5)
        w._person(rt, ft, person(1), t, V[9], 100, 5, 90.0, np.array([600, 200, 700, 300.0]), img, 1000.0 + t)
    pid = ft.who(1)["personId"]
    assert reg.ids() == {pid} and w.stats["newPersons"] == 1
    assert (reg.dir / pid / "face_1.jpg").exists() and (reg.dir / pid / "body.jpg").exists()
    ft.update_tracks(20.0, [person(4, x=0.7)])           # back later on a new track: same ID, no duplicate
    for t in (20.0, 20.5):
        w._person(rt, ft, person(4, x=0.7), t, V[9], 100, 5, 90.0, np.array([600, 200, 700, 300.0]), img, 2000.0)
    assert ft.who(4)["personId"] == pid and reg.ids() == {pid}


def test_frame_tiles_and_face_assignment():
    from vision.engine.face_worker import assign_face, frame_tiles
    assert frame_tiles(704, 576) == [(0, 0, 704, 576)]
    t = frame_tiles(1920, 1080)
    assert len(t) == 2 and t[0][0] == 0 and t[1][2] == 1920 and t[0][2] > t[1][0]      # overlapping halves
    assert len(frame_tiles(3840, 2160)) == 4
    faces = np.array([[610, 120, 660, 180], [900, 100, 950, 160], [600, 700, 650, 760]], float)
    box = (0.3, 0.1, 0.36, 0.7)                          # x 576..691, y 108..756 on 1920 x 1080
    assert assign_face(box, 1920, 1080, faces, set()) == 0       # in the top part of this person's box
    assert assign_face(box, 1920, 1080, faces, {0}) is None      # the face low in the box is not theirs


def test_revived_track_keeps_an_auto_person_id_and_purge_keeps_persons():
    ft = tracker()
    ft.update_tracks(0.0, [person(1), person(2, x=0.6)])
    ft.set_person(1, "per_0123456789abcdef")
    face(ft, 2, 0.0, "emp_b", 0.62)
    ft.update_tracks(5.0, [])                            # both tracks end
    ft.purge({"emp_b"})                                  # person entries have no employeeId: kept, no error
    ft.update_tracks(6.0, [person(1), person(2, x=0.6)])  # ByteTrack revives both ids
    assert ft.who(1)["personId"] == "per_0123456789abcdef"
    assert ft.identity(2)["employeeId"] == "emp_b"


def test_face_search_skips_tiles_where_nobody_waits():
    from vision.engine.face_worker import FaceWorker
    calls = []

    class M:
        det_large = 640

        def detect(self, img, size):
            calls.append(img.shape)
            return np.zeros((0, 4)), np.zeros(0), np.zeros((0, 5, 2))
    fw = FaceWorker(None, M(), None)
    img = np.zeros((2160, 3840, 3), np.uint8)
    fw.detect_frame(img)
    assert len(calls) == 4                                   # 4K: 2 x 2 tiles
    calls.clear()
    fw.detect_frame(img, [(100, 100, 300, 400)])             # one head, top-left
    assert len(calls) == 1
    calls.clear()
    fw.detect_frame(img, [])
    assert calls == []


def test_gallery_learns_live_prints_and_forgets_removed_people(tmp_path):
    g = FaceGallery(tmp_path)
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=512), rng.normal(size=512)
    a, b = (a / np.linalg.norm(a)).astype(np.float32), (b / np.linalg.norm(b)).astype(np.float32)
    g.entries = [{"faceId": "f1", "checksum": "x", "employeeId": "emp_a"}, {"faceId": "f2", "checksum": "y",
                                                                           "employeeId": "emp_b"}]
    g.prints = {"f1": a, "f2": b}
    g.people = {"emp_a": {}, "emp_b": {}}
    g._rebuild()
    cam = rng.normal(size=512).astype(np.float32)                 # how emp_a looks on the camera
    cam /= np.linalg.norm(cam)
    assert g.match(cam)[1] < 0.3
    assert g.add_live("emp_a", cam) and not g.add_live("emp_a", cam)   # a near-duplicate adds nothing
    assert not g.add_live("emp_x", cam)                                 # not an employee
    emp, best, _ = g.match(cam)
    assert emp == "emp_a" and best > 0.99
    assert (tmp_path / "faces" / "live.npz").exists()
    g.entries = [e for e in g.entries if e["employeeId"] != "emp_a"]    # removed in the portal
    g._rebuild()
    assert "emp_a" not in g.live
    with np.load(tmp_path / "faces" / "live.npz") as z:
        assert "emp_a" not in z["employee_ids"].tolist()


def test_body_reid_at_the_same_seat_after_minutes():
    from vision.engine.identity import LostRegistry
    reg = LostRegistry()
    feat = np.ones(4, np.float32) / 2
    reg.add("emp_a", [feat], "cam_1", "ground", (0.40, 0.30, 0.50, 0.70), 0.0)
    assert reg.candidates("cam_1", "ground", 300.0, (0.41, 0.31, 0.51, 0.71))     # same seat, 5 min later
    assert not reg.candidates("cam_1", "ground", 300.0, (0.70, 0.30, 0.80, 0.70))  # elsewhere
    assert not reg.candidates("cam_1", "ground", 1000.0, (0.41, 0.31, 0.51, 0.71))  # too long ago
