# Parogates Vision Node

Edge AI service for the NVIDIA Jetson Orin Nano. It watches products moving through the plant, detects and
tracks every item, identifies **which registered product** it is, counts each item exactly once, and
**rejects** items that match no registered product. Results go as JSON to the Parogates backend
(Node.js/Express + MySQL, on another machine), which stores counts and drives the dashboard.

This repository is **only the AI part on the Jetson**. `mock_backend/` is a small test stub that imitates the
backend's two vision endpoints so the node can be tested on its own; it is not production code.

```
camera / video ─► decode (nvv4l2 HW) ─► YOLO11s TensorRT ─► ByteTrack ─► crops ─► DINOv2 TensorRT + colour
                                                                                    │
            backend ◄─ reporter (SSD spool, batches) ◄─ count (line/track) ◄─ vote & match against gallery
                                                                                    ▲
                    catalog (photos + 3D models) ─► crop / augment / render ─► embeddings (cached on SSD)
```

## How identification works

1. **Detect** with YOLO11s (COCO), TensorRT FP16. Classes are limited to the catalog's `detectionLabel`s
   (e.g. `bottle`) unless a product has an empty or non-COCO label, in which case all classes are kept.
2. **Track** with ByteTrack: one stable `trackId` per physical item.
3. **Embed** good crops (large, confident, not cut by the frame edge) on track ages 1, 3, 6, 10, … until
   `maxVotes`. The vector is DINOv2 ViT-S/14 (384-d, TensorRT FP16) **fused with an HSV colour histogram**:
   cosine = 0.6·DINOv2 + 0.4·colour (`COLOR_WEIGHT`). DINOv2 alone is nearly colour-blind (it is trained
   with colour-jitter), so two same-shaped bottles of different colours looked alike; see "Measured results".
4. **Match** against the gallery: every vector of every product is kept, and the per-product score is the
   **max** similarity, as in face recognition.
5. **Vote**: scores are averaged over the track's votes; best ≥ `acceptThreshold` → accepted, else rejected.
6. **Count** once per track when its centre crosses the line (`line` mode, with a hysteresis band so jitter
   on the line can't double count) or when the track ends after ≥ 5 frames (`track` mode). The
   `item.counted` message is sent once the decision has `minVotes` votes (or 12 frames after the crossing).

**Gallery** (rebuilt only when the catalog `version` changes; cached per media id + file hash):

- photos → YOLO crop of the product (fallback: whole image) + 8 augmentations (flip, ±10 % scale,
  brightness/contrast, ±8° rotation);
- 3D models (glb, gltf, obj+mtl, stl, ply; fbx if `assimp` is installed; usdz skipped) → headless GPU renders,
  azimuth 0–345° every 15°, elevations −10°, 15°, 35°, on neutral backgrounds plus real plant backgrounds
  (empty conveyor frames saved automatically to `data/backgrounds/`).

## Layout

```
vision/        main.py api.py config.py schemas.py jobs.py pipeline.py sources.py detector.py embedder.py
               gallery.py catalog.py render3d.py tracking.py counting.py reporter.py preview.py telemetry.py
               run.py (CLI)  logutil.py  licensing.py setup_api.py static/setup.html (licence)
               monitor.py ui_api.py (dashboard backend)
frontend/      React dashboard (Vite), built into frontend/dist/
mock_cloud/    app.py: test stub of the cloud licensing API (Ed25519, activate/verify/public-key/logo)
scripts/       export_engines.py  evaluate.py  train_detector.py  train_embedder.py  make_test_data.py
mock_backend/  app.py (test stub), catalog/<productId>/ (test products), videos/ (test video + ground truth)
tests/         unit tests (counting, decisions, spool replay, catalog diff)
data/          (DATA_DIR) models/ media/ gallery/ videos/ spool/ logs/ crops/ backgrounds/ outputs/
parogates-vision.service   systemd unit
```

## Install (JetPack 6.2 / L4T 36.4.7 — already done on this device)

```bash
cd /mnt/ssd/parogates-vision
python3 -m venv --system-site-packages venv          # keeps JetPack's TensorRT + OpenCV(GStreamer)
./venv/bin/pip install --index-url https://pypi.jetson-ai-lab.io/jp6/cu126 torch==2.10.0 torchvision==0.25.0
./venv/bin/pip install -r requirements.txt
./venv/bin/pip install --no-deps ultralytics==8.4.115
./venv/bin/python -c "import torch, cv2; print(torch.cuda.is_available(), 'GStreamer: YES' in cv2.getBuildInformation())"
cp .env.example .env    # then set VISION_DEVICE_KEY and BACKEND_URL
```

If anything replaces torch with a PyPI build (`torch.cuda.is_available()` → False), reinstall it with
`--force-reinstall --no-deps` from the Jetson index. Never install `opencv-python` into this venv.

## Export the TensorRT engines

```bash
./venv/bin/python scripts/export_engines.py                  # both (≈ 10 min)
./venv/bin/python scripts/export_engines.py --only embedder  # DINOv2 only
```

Creates `data/models/yolo11s.engine` and `data/models/dinov2_vits14.engine`, and checks the FP16 embedder
against PyTorch (cosine must be ≥ 0.99; measured 0.99998). Engines depend on the device and TensorRT version:
rebuild after a JetPack upgrade. The build needs ~2 GB of free RAM; close the browser if it fails with
"out of memory".

## Run

```bash
# as a service (start on boot, restart on failure, jetson_clocks first)
sudo cp parogates-vision.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now parogates-vision
journalctl -u parogates-vision -f            # or: tail -f data/logs/vision.log

# in the foreground
./venv/bin/python -m vision.main

# CLI, no API, no backend needed
./venv/bin/python -m vision.run --source video.mp4 --line 0.5,0,0.5,1 --dry-run
./venv/bin/python -m vision.run --source rtsp://user:pass@192.168.1.22:554/stream1 --line 0,0.6,1,0.6 --dry-run
./venv/bin/python -m vision.run --source "https://youtu.be/<id>" --mode track --dry-run
```

`--dry-run` prints every message as a JSON line (stdout) and writes an annotated video to `data/outputs/`.
Add `--catalog-dir mock_backend/catalog` to build the gallery from a local folder instead of the backend.

## API (device side, port `HTTP_PORT`, header `X-Device-Key` on every request)

| Method | Path | |
|---|---|---|
| GET | `/health` | device, models, catalog (incl. `skipped` products), running/queued jobs, spool backlog |
| POST | `/catalog/sync` | 202, re-fetch now (also polled every `CATALOG_POLL_SECONDS`) |
| POST | `/jobs` | 201 `{jobId, status:"queued"}`; 400 with `errors[]`; 409 if the jobId is queued/running |
| GET | `/jobs/{id}` | status, startedAt, endedAt, error, stats |
| POST | `/jobs/{id}/stop` | 200 `{jobId, status:"stopped"}` |
| GET | `/jobs/{id}/preview.mjpg` | annotated MJPEG ≤ 10 FPS, ≤ 960 px |
| GET | `/jobs/{id}/preview.jpg` | latest annotated frame |

At most 2 jobs run at once; the rest queue. Messages to the backend (`job.status`, `item.counted`, `stats`
every 5 s, `alert`) follow the contract exactly. Each message is appended to `data/spool/<job>/` **before**
it is sent and is sent in order from there, so outages and even crashes lose nothing. Spools left over from
a previous run are replayed at startup, and a reply with `data.stop: true` stops the job.

## Licence (cloud activation) — `/setup`

The AI server processes **no video until it holds a valid licence**. Open **http://<jetson-ip>:8090/setup**
(any machine on the local network; public addresses are refused):

1. In the Parogates cloud, register the company and download `parogates-activation-<company>.json`.
2. On `/setup`, drop the file (the Cloud URL fills in from it, or from `CLOUD_URL` in `.env`), press **Activate**.
3. The page then shows the organisation, logo, licence expiry, licensed cameras and enabled AI events.
   The first visit asks for a new **local admin password** (min. 8 characters, scrypt hash in
   `DATA_DIR/admin.json`); every later visit asks for it. **Cameras** lists what the portal configured, read-only,
   with **Download configuration now**.
   **Check now** re-verifies with the cloud; **Replace licence** takes a new file (e.g. after an admin reset);
   **Log out device** deletes the licence, pinned key and logo from the device and stops all jobs, so an
   activation file has to be uploaded again. The cloud keeps the licence bound to the device until an admin resets it.

How it works (`vision/licensing.py`):
- `deviceId` = sha256 of `/etc/machine-id`; the cloud binds one licence to one device.
- `POST {CLOUD_URL}/api/v1/licensing/activate` returns a key `PGL1.<payload>.<Ed25519 signature>`. The device
  checks the signature with the cloud public key **pinned at activation**, plus `dev` and `exp`, at start-up,
  before every job and on every verify. Limits come from the **signed** payload (`cams`, `events`, `exp`).
- Re-verified at start-up and every `VERIFY_INTERVAL_HOURS` (±10 min jitter). Network error / 5xx: state
  `grace` for up to `OFFLINE_GRACE_DAYS` since the last successful verify (retries after 1, 5, 30 min, then
  hourly); after that `expired`. 401/403: state `invalid`, running jobs stop, the cloud's message is shown.
  429: wait 15 min, not counted as offline.
- Enforcement: `POST /jobs` answers 403 `Device is not licensed. Open /setup to activate.` when the state is
  not `active`/`grace`, `Licence allows N cameras.` above the camera limit (distinct `cameraId`, or source URL
  without one), and refuses jobs when `product_counting` is not licensed. Without `product_rejected`, unknown
  items are neither counted nor reported. `licensed_events()` is there for future detectors.
- Files in `DATA_DIR/license/` (mode 700): `license.json` (600, latest cloud data + state, never the
  activation code), `public-key.pem`, `logo.<png|jpg|webp>` (≤ 2 MB, magic bytes checked, re-downloaded only
  when `logoUpdatedAt` changes). All writes are atomic.
- The old cloud endpoints `/vision/catalog` and `/vision/ingest` are optional: a 404 is logged once and skipped.

| Method | Path | |
|---|---|---|
| GET | `/setup` | the setup page |
| POST | `/setup/activate` | multipart `cloudUrl`, `file`; errors return the cloud's `message` (and `errors`) |
| POST | `/setup/verify` | verify now; `{outcome: ok/offline/rate_limited/rejected, ...licence}` |
| POST | `/setup/logout` | forget the licence on this device (back to unlicensed) |
| GET | `/setup/license` | licence and state, without the key |
| GET | `/setup/logo` | cached organisation logo |

`GET /health` (device key) has a `license` block: `licensed, state, organization, expiresAt, maxCameras,
camerasInUse, events, lastVerifiedAt`.

## Event engine — cameras and AI events from the cloud (`/edge/*`)

Once licensed, the device runs whatever the portal configured for it. Nothing about cameras or events is edited
on the device.

- **Config:** `GET /edge/config` every `configPollSeconds` (`If-None-Match`, 304 = unchanged), cached in
  `DATA_DIR/engine/config.json` and used straight away after a reboot. A new version is applied without a restart:
  added cameras start, removed ones stop, changed rules reload, streams with an unchanged URL stay open. Before
  it is applied it is limited by the **signed licence**: at most `cams` cameras, only codes in `events`.
- **Streams:** one decoder per camera through the GStreamer bindings and `nvv4l2decoder` (H.264, then H.265),
  FFmpeg as a per-camera fallback; Hikvision `/Channels/x01` and Dahua `subtype=0` URLs use their substream for
  analysis. Reconnects back off 1–30 s. Statuses: `online`, `offline`, `error` with a short reason
  ("RTSP 401: wrong camera password").
- **Detection:** one shared YOLO11s TensorRT engine, round-robin over cameras, each at most `ENGINE_MAX_FPS`
  (default 8) and its `frameRate`; when the detector is saturated every camera's fps is lowered in proportion.
  ByteTrack per camera (buffer 30 frames, match 0.8).
- **Handlers:** `vision/engine/handlers.py` → `EVENT_HANDLERS`. Enabled codes without a handler, or whose model
  isn't installed, are listed in `/health` → `engine.unsupportedEvents` and reported in the heartbeat as a
  `stopped` model.
- **Results:** every result is written to `DATA_DIR/engine/spool.db` (snapshots next to it) with a UUID before it
  is uploaded to `POST /edge/incidents` in batches of `maxBatch`; accepted and duplicate ids are removed,
  rejected ids are logged once per reason and dropped; offline batches back off and are retried. Caps: 20,000
  items / 5 GB, oldest low-severity results dropped first.
- **Heartbeat** every `heartbeatSeconds`; a different `configVersion` in the reply triggers a config fetch.
  **Previews** on first connect / new URL and every `previewEveryMinutes` (≤ 1280 px, never more than every
  5 min on reconnects). **Live view:** `GET /edge/live` every `livePollSeconds`, frames ≤ 960 px every
  `frameSeconds` for the listed cameras.
- **Status codes:** 401 → verify once, then stop; 403 → stop all cameras and show the cloud's message on
  `/setup` (the 12 h verify continues; **Check now** resumes once the cloud accepts the device again);
  429 → pause 60 s; 5xx / no network → keep running from the cache, spool the results.

| Supported now | How |
|---|---|
| `person_counting`, `visitor_counting`, `passenger_counting`, `people_flow_analysis`, `vehicle_entry`, `vehicle_exit`, `traffic_vehicle_count`, `school_bus_count`, `bottle_counting`, `object_counted` | totals per `countIntervalSeconds`: tracks crossing the line (3 frames on the new side, once per track, `direction`), or entering the zone, or new tracks when neither is set; zero intervals skipped |
| `head_count` | median of distinct people in the zone over 10 s; every 5 min, on a change ≥ 3, zeros hourly |
| `queue_too_long`, `inventory_mismatch` | count in the zone meets the condition for 60 s; one alert per occurrence, snapshot |
| `office_grouping` | ≥ `threshold` people within 0.15 of the frame width for 60 s; one alert per group, snapshot |
| `camera_offline`, `video_stream_lost`, `camera_blurred`, `low_light`, `camera_obstruction`, `camera_tampering` | stream state / image statistics held for `threshold` s; no snapshot |
| `high_cpu_usage`, `high_gpu_usage`, `device_overheating`, `low_storage`, `processing_delay`, `ai_model_failure`, `network_disconnected`, `database_failure` | checked every 30 s, cooldown 300 s, `cameraId: null` |

Not yet (reported as unsupported): desk / seated / fall events (pose model), attendance and unknown person (face
model + `/enrol`), phone use (action model), PPE / hygiene (PPE model), box / pallet / package / production and
kitchen objects (custom detector).

**Live view (30 fps, AI drawn on the same frame):** the device long-polls `GET /edge/live?wait=25&known=…`; for
each camera in `data.streaming` the engine runs the detector on that camera's new frames as they are decoded,
and hands each frame **with its own tracks** to a per-camera sink (`vision/engine/live.py`) that draws (boxes in
class colours with `class conf #id`, zones, lines with direction arrows, live counts, a red border for 3 s after an
alert, camera name / time / fps / AI ms), encodes JPEG (OpenCV / libjpeg-turbo, ~4 ms at 960 px) and writes it into
one chunked `POST /edge/cameras/{id}/stream?v=2` (`>IQ` length + capture time t0 ms + JPEG; fallback
`POST …/frame`). Low-latency RTSP (`latency=0`, `drop-on-latency`, `disable-dpb`); the newest frame always wins
(at most 2 frames, none older than 66 ms, wait in a sink). When the detector can't do every frame of every watched
camera, all watched cameras share it with a common stride (every 2nd / 3rd frame) and the frames between get
ByteTrack's Kalman-predicted boxes; unwatched cameras keep their analysis rate. Per-camera stage timings are
logged every 10 s (`live stats`) and shown in `/health` → `liveView`. Set `ENGINE_USE_SUBSTREAM=false` when a
camera's substream runs below 30 fps.

Local endpoints (LAN only): `GET /health` (no password: licence, config version and age, cameras with fps,
dropped frames and errors, inference ms, unsupported events, spool, last upload, last 20 results);
`GET /engine/cameras/{id}/frame.jpg` and everything under `/setup` (admin password, set on first visit).

## Dashboard — `/`

**The menu follows the licence.** An office licence (`ind: ["office"]` or office event codes) gets a **Workplace**
group: Workplace overview, Desks & working time, Phone usage, Head count, Office grouping, Attendance (marked
*setup* until face recognition is installed). Products and Jobs appear only when `product_counting` is licensed.
Live view, Cameras and Events show the cloud-configured cameras with the AI drawn on the video (local MJPEG from
the same drawing as the portal's live view).

- **Desks & working time:** a *seat* is a place where someone stayed put for 5 s (desk cameras rarely see legs or
  chairs; a chair under the person also counts) and survives track-id changes. The timer (green) counts while
  someone sits there (desk time and away share one seat list per camera; a half-hidden person keeps the seat);
  standing up (head rising > 45% of the seated height and the body growing > 30%) or leaving ends it after 5 s.
  Chairs nobody sits on are labelled *empty chair* on the video. A sitting
  becomes a `desk_working_time` record after `threshold` s (60), split every 15 min. When a seat empties, a **red
  countdown** to the `away_from_desk` threshold runs on the dashboard and on the video; at the threshold one
  alert with a picture of the empty desk is sent.
- **Phone-use model (not active yet):** `scripts/build_phone_dataset.py` + `scripts/train_phone_cls.py` train a
  "person using a phone" classifier (Open Images: 1,493 users / 6,556 non-users; held-out: 59% of users caught at
  1.9% false alarms). It mistook people typing on laptops for phone users in this office, so it is not deployed
  (`data/models/phone_use_cls.engine` is what the engine would load). Meanwhile every Claude scene check saves the
  people in the frame as labelled office crops in `data/training/phone_use/office/{phone,no_phone}`
  (`COLLECT_PHONE_TRAINING`); retrain on them (plus the Open Images set) once there are a few hundred phone crops.
  Training on the Jetson needs the service stopped and runs without pinned memory (the CMA pool is too small).
- **Chairs (with Claude):** Claude's scene check lists every chair (also back-row chairs behind dividers) and
  whether someone sits on it; a 10 s zoomed survey of the full-resolution frame snaps each chair to its exact
  position, adds chairs Claude missed (desk dividers / monitor backs are filtered out: too wide or mostly one
  strong colour) and finds half-hidden people. Each chair then has a state: **occupied** (only the person is
  drawn), **left** (someone sat there for 3 s and has been gone for 5 s: a red `LEFT 04:12 · alert in 25:48` timer
  runs on the chair, and at the away-from-desk threshold one alert is sent with a picture of the empty chair), or
  **empty chair** (nobody sat there). People are detected on two zoomed halves of each wide frame, so far and
  half-hidden people are found.
- **Phone usage (immediate):** each person is cropped from the full-resolution frame about twice a second and the
  detector looks for a phone in the crop (a phone is a few pixels in the whole frame). A phone counts only when
  it is **touched**: the pose model (`data/models/yolo11n-pose.engine`, run only when a phone is near someone) puts
  a wrist at it, or it is at the face with a hand close by; a phone lying on the desk is drawn faintly and never
  counts (without the pose model: only a phone that moved counts). Something covering the eyes / nose (glasses,
  a hand at the face) is never a phone; a phone that lay still for 8 s is a *resting* phone and touching it counts
  only once it is picked up. Once a touched phone is seen >= 3 times over >= 1 s (mean confidence >= 0.42, one
  detection >= the event's minConfidence), the alert fires at once with a picture boxing the person and the phone; further records follow
  every cooldown while the use goes on. `/health` → `engine.cameras[].phoneScan.recent` lists the last checks
  (confidence, in hand or not) for tuning; lower `minConfidence` of Mobile Phone Usage in the portal if real
  uses stay just below it. Phones need resolution: set `ENGINE_PREFER_MAIN_STREAM=true` when the portal URL is a
  camera substream.
- People are shown as *person #id* until face enrolment exists; then records carry the employee code and name.

Open **http://localhost:8090/** on the device (unlicensed devices are sent to `/setup`). The sidebar has:

- **Overview** – KPIs, items per minute, acceptance rate, counts by camera, latest events, CPU/GPU, catalog
- **Live view** – running jobs with the annotated preview, queued jobs
- **Cameras** – per-camera totals, items per minute stacked by camera, licence slots in use; click a camera for
  its products, jobs and events
- **Events** – licensed event types, events per minute, match-score histogram against the accept threshold,
  alerts by type, and a filterable / pausable live event feed
- **Products** – counts by product and category, searchable catalog
- **Jobs**, **Activity log**, **System health** and **Licence** (with Check now and Log out device)

Charts and the event feed cover the last 30 minutes / 2000 events (kept in memory, cleared on restart). `/ui/api/*` answers only this machine unless `UI_REMOTE_ACCESS=true`.

The React source is in `frontend/`; the service serves `frontend/dist/`, so rebuild after a UI change:

```bash
cd frontend
npm install           # first time only
npm run build         # -> frontend/dist, picked up without restarting the service
npm run dev           # development: http://localhost:5173, API proxied to :8090
```

| Method | Path | |
|---|---|---|
| GET | `/ui/api/status` | licence / cloud summary |
| GET | `/ui/api/dashboard?since=<ms>` | health, totals, products, jobs, history points newer than `since` |
| GET | `/ui/api/logs?level=INFO&limit=100` | newest entries of `data/logs/vision.log` |
| GET | `/ui/api/jobs/{id}/preview.mjpg` | live preview without the device key |
| POST | `/ui/api/catalog/sync` | 202 |

## Test

```bash
./venv/bin/python -m pytest -q tests                       # unit tests (incl. licensing)
./venv/bin/python scripts/make_test_data.py                # synthetic catalog + 60 s conveyor video + ground truth
./venv/bin/python -m uvicorn mock_backend.app:app --port 5050   # backend test stub (BACKEND_URL=http://127.0.0.1:5050)
./venv/bin/python scripts/evaluate.py --video mock_backend/videos/synthetic_conveyor.mp4 \
    --gt mock_backend/videos/synthetic_conveyor_gt.csv --items mock_backend/videos/synthetic_conveyor_items.csv \
    --line 0.5,0,0.5,1 --catalog-dir mock_backend/catalog
```

Test stub controls: `POST /mock/downtime?seconds=300` (ingest answers 503), `POST /mock/stop/{jobId}`
(next reply carries `stop: true`), `GET /mock/summary`. Received messages go to `mock_backend/received/`.

**Licensing offline:** `./venv/bin/python -m uvicorn mock_cloud.app:app --port 5050` creates an approved test
company and writes `mock_cloud/activation-test.json`; upload it on `/setup` with Cloud URL
`http://127.0.0.1:5050`. Controls: `POST /mock/orgs {name,cams,events}` (new company, returns its file),
`POST /mock/orgs/{org}/suspend|approve|reset|revoke`, `POST /mock/fail?status=503&count=1` (next verify fails),
`GET /mock/state`. Delete `data/license/` afterwards: that licence belongs to the mock cloud.

**Against the real cloud:** `curl http://192.168.168.37:5000/api/v1/health`; register a test company at
`http://192.168.168.37:5173/register` and download its file; activate on `http://<jetson-ip>:8090/setup` and
check `/health`; suspend the company in the cloud's Organisations page and press **Check now** (jobs stop);
approve it again and **Check now** (jobs run again).

## Tune `acceptThreshold` (do this on real plant footage)

The backend sends `acceptThreshold` per job. Its right value depends on the camera, lighting and products, so
**measure it; don't guess**:

1. Record 5–10 minutes of normal production, including some items that are *not* in the catalog.
2. Count them by hand per product: `counts.csv` with `product,count` (`REJECTED` for unregistered items).
3. `./venv/bin/python scripts/evaluate.py --video plant.mp4 --gt counts.csv --line ...`

The script runs the video once, re-decides every item at thresholds 0.40–0.90, prints counting accuracy,
per-product precision/recall and the reject rate, and recommends the middle of the best range. Set that
value in the dashboard. Every `item.counted` carries `topMatches`, so the backend can also show "closest
product" for rejected items.

## Improve accuracy with plant data

- **Better catalog media**: photos of the real product from several sides, on plain backgrounds, plus
  accurate 3D models with textures. Products with no media appear in `/health → catalog.skipped`.
- **Training crops** are saved automatically for accepted items with similarity ≥ 0.85:
  `data/crops/<productId>/*.jpg` (≤ 5000 per product). Delete wrong ones; add hand-sorted hard cases in the
  same layout and pass that folder with `--extra`.
- **Embedder (ArcFace, as in InsightFace)**: stop the service, then
  `./venv/bin/python scripts/train_embedder.py --epochs 15` and
  `./venv/bin/python scripts/export_engines.py --only embedder --embedder-weights data/models/dinov2_vits14_arcface.pt`.
  Restart: the gallery is re-embedded automatically.
- **Detector** (if items are missed or boxes are poor):
  `scripts/train_detector.py extract → autolabel → (correct boxes in CVAT / Label Studio) → train`, then
  `export_engines.py --only detector --detector-weights ...` and set `DETECTOR_MODEL` in `.env`.

## Measured on this device (Orin Nano 8 GB, MAXN_SUPER, synthetic 720p30 conveyor video)

| | Result |
|---|---|
| Counting | 43 / 43, 0 double counts (line mode), in every run |
| Recognition (2 registered + 1 unregistered product) | 36/36 correct, 7/7 rejected at threshold 0.58–0.62 |
| A product added via 3D model only (sync, no restart) | recognised 7/7 after a 2.4 s sync |
| One job, uncapped, preview watched | ~35 FPS through the API; 53 FPS CLI (HW decode) |
| Two jobs at once | ~20 FPS each |
| Service RAM | 1.4 GB idle, 2.0 GB with one job |
| Temperature | 64–65 °C under load |
| Backend outage 25 s mid-job | 0 messages lost, 0 duplicates, replayed in order |

The video is synthetic (rendered bottles), so it proves the pipeline but **not real-world accuracy**: repeat
`evaluate.py` on plant footage before go-live. Without the colour fusion, DINOv2 alone placed the
unregistered bottle *above* a registered one (gap −0.04); with `COLOR_WEIGHT=0.4` the gap was +0.07.

## Operations

- RAM: the board has 7.4 GB shared between CPU and GPU. With the desktop, a browser, VS Code and the other
  `ai-server` (port 8800) running, only ~2 GB is free. For production, run headless
  (`sudo systemctl set-default multi-user.target`) and add the 8 GB swap file on the SSD (below).
- Alerts sent to the backend: `source_lost` / `source_reconnected` (RTSP backoff 1, 2, 5, 10, 30 s, forever),
  `low_fps` (< 50 % of target for 30 s), `catalog_empty`, `overheat` (≥ 85 °C), `model_error`,
  `disk_low` (< 10 GB).
- Logs: JSON, rotated, `data/logs/vision.log` (5 × 20 MB). RTSP passwords are masked in logs.
- Graceful shutdown (SIGTERM): stops jobs, emits final `stats` and `job.status`, flushes spools.

8 GB swap file on the SSD (one time, needs sudo):

```bash
sudo fallocate -l 8G /mnt/ssd/swapfile && sudo chmod 600 /mnt/ssd/swapfile
sudo mkswap /mnt/ssd/swapfile && sudo swapon /mnt/ssd/swapfile
echo '/mnt/ssd/swapfile none swap sw,nofail 0 0' | sudo tee -a /etc/fstab
```
