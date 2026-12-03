import threading
from types import SimpleNamespace


from vision.catalog import Catalog, Media, Product, diff_catalogs
from vision.reporter import Reporter, Spool, make_message


def settings(**kw):
    base = dict(vision_device_id="dev", vision_device_key="k", report_interval_sec=0.05, report_batch_size=5,
                report_timeout_sec=2.0)
    base.update(kw)
    return SimpleNamespace(**base)


# --- spool -----------------------------------------------------------------------------------------

def test_spool_reads_in_order_and_resumes_from_commit(tmp_path):
    sp = Spool(tmp_path / "s")
    for i in range(12):
        sp.append({"n": i})
    batch, off = sp.read_batch(5)
    assert [m["n"] for m in batch] == [0, 1, 2, 3, 4]
    sp.commit(off)
    sp.close()
    sp2 = Spool(tmp_path / "s")  # e.g. after a restart
    batch, off = sp2.read_batch(100)
    assert [m["n"] for m in batch] == list(range(5, 12))


def test_spool_ignores_partial_line(tmp_path):
    sp = Spool(tmp_path / "s")
    sp.append({"n": 1})
    with open(sp.path, "a") as f:
        f.write('{"n": 2')  # being written
    batch, _ = sp.read_batch(10)
    assert [m["n"] for m in batch] == [1]


# --- reporter against a flaky in-process backend ---------------------------------------------------

class FlakyBackend:
    def __init__(self, fail_first: int):
        self.fail_left = fail_first
        self.received: list[dict] = []
        self.lock = threading.Lock()

    def post(self, url, json=None):
        with self.lock:
            if self.fail_left > 0:
                self.fail_left -= 1
                return SimpleNamespace(status_code=503, text="down", json=lambda: {})
            self.received.extend(json["messages"])
            return SimpleNamespace(status_code=200, text="",
                                   json=lambda: {"success": True, "data": {"received": len(json["messages"]), "stop": False}})


def test_replay_after_outage_keeps_order_and_loses_nothing(tmp_path, monkeypatch):
    import vision.reporter as rep_mod

    backend = FlakyBackend(fail_first=3)

    class FakeClient:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def post(self, url, json=None): return backend.post(url, json)

    monkeypatch.setattr(rep_mod.httpx, "Client", FakeClient)
    monkeypatch.setattr(rep_mod.time, "sleep", lambda s: None)  # skip backoff waits
    r = Reporter(settings(), "j1", "http://x/ingest", tmp_path / "sp")
    msgs = [make_message("item.counted", n=i) for i in range(57)]
    for m in msgs:
        r.emit(m)
    r.close()
    r.thread.join(10)
    assert [m["n"] for m in backend.received] == list(range(57))
    assert len({m["id"] for m in backend.received}) == 57
    assert not (tmp_path / "sp").exists()  # spool removed once delivered


def test_backend_stop_flag_calls_on_stop(tmp_path, monkeypatch):
    import vision.reporter as rep_mod

    stopped = threading.Event()

    class StopClient:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def post(self, url, json=None):
            return SimpleNamespace(status_code=200, text="", json=lambda: {"success": True, "data": {"received": 1, "stop": True}})

    monkeypatch.setattr(rep_mod.httpx, "Client", StopClient)
    r = Reporter(settings(), "j2", "http://x/ingest", tmp_path / "sp", on_stop=lambda jid: stopped.set())
    r.emit(make_message("stats", fps=1))
    assert stopped.wait(5)
    r.close()


def test_messages_have_unique_uuid_ids():
    ids = {make_message("stats")["id"] for _ in range(1000)}
    assert len(ids) == 1000


# --- catalog diff ----------------------------------------------------------------------------------

def prod(pid, updated="t1", media=((1, "t1"),)):
    return Product(id=pid, code=f"P{pid}", name="", updated_at=updated,
                   images=[Media(id=m, url=f"/u/{m}.jpg", kind="image", format="jpg", updated_at=u) for m, u in media])


def test_catalog_diff():
    old = Catalog("a", "", [prod(1), prod(2), prod(3)])
    new = Catalog("b", "", [prod(1), prod(2, media=((1, "t1"), (5, "t2"))), prod(4)])
    d = diff_catalogs(old, new)
    assert d == {"added": [4], "removed": [3], "changed": [2]}


def test_catalog_diff_from_nothing():
    assert diff_catalogs(None, Catalog("a", "", [prod(1)]))["added"] == [1]
