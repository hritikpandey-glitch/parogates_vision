# Cloud: auto person IDs (name people the device saved itself)

The device (Jetson) gives every new face it sees a permanent ID, `per_` + 16 hex (e.g. `per_3f9a1c0b7d2e4a51`),
the first time that person's face is seen clearly, if they are not on the employee face list. The cloud needs
to receive those people, show them, and let an admin put a name on them.

## 1. Receive new people: `POST /api/v1/edge/persons`

The device calls this with the usual licence headers (`Authorization: License <key>`, `X-Device-Id`). Up to 5
people per call. The device retries every 5 minutes until it gets a 2xx. A person is sent again whenever a new
face picture is added, so the same `personId` can arrive more than once: update the existing person, don't
duplicate it.

```json
{ "persons": [ {
    "personId": "per_3f9a1c0b7d2e4a51",
    "firstSeenAt": "2026-11-23T11:02:14Z",
    "lastSeenAt": "2026-11-23T11:40:02Z",
    "cameraId": "cam_4ee664d0a8d512b1",
    "cameraIds": ["cam_4ee664d0a8d512b1"],
    "faces": [ { "index": 1, "image": "<base64 JPEG, face with margin, max 200 px>",
                 "facePx": 104, "yaw": 6.5, "sharpness": 88.0 } ],
    "body": "<base64 JPEG, whole person, max 320 px, or null>"
} ] }
```

Answer `{"success": true}` with any 2xx status.

## 2. Show them and let the admin name them

- Add a list "New people seen by the AI" with the face pictures, the body picture, the camera and the
  first-seen and last-seen times.
- **Name** links the person to an employee, either existing or newly created. The face pictures can become that
  employee's face photos.
- **Delete** removes the person.

## 3. Tell the device: `GET /api/v1/edge/faces`

- After naming, list the employee as usual, with their face photos, and add the person IDs they now cover:

  ```json
  { "employeeId": "emp_…", "code": "EMP-104", "name": "…", "faces": [ … ],
    "personIds": ["per_3f9a1c0b7d2e4a51"] }
  ```

- For deleted people, add `"removedPersonIds": ["per_…"]` at the top level of `data`. Keep them listed for 7 days.
- Change the list `version` whenever either of these changes. Within about 30 s, the device deletes its own
  record of those people. From then on, the employee is recognised under their `employeeId`.

## 4. Events

- Events about a person who isn't an employee carry `details.personId`.
- Groups carry `details.personIds`.
- Once a `personId` is linked to an employee, show that employee's name on old events with that `personId` too.
- For desk sessions, `details.sessionStart` is the same for every 15-minute part of one sitting. Use it to put a
  name on the parts that were sent before the person was recognised.

## Privacy (POPIA)

These are face pictures of people, including visitors, who never enrolled. The office should display a notice
that cameras record faces.

The device deletes people who haven't been named and weren't seen for 30 days. The cloud should apply the same
rule to the people it keeps without a name.
