"""Claude (Anthropic API) as a second opinion for the office events.

* verify(): before a phone / away-from-desk / grouping alert is sent, Claude looks at the frame (the person or
  desk boxed in red) plus a close-up and confirms or rejects it.
* audit(): every CLAUDE_AUDIT_SECONDS Claude counts the people in a camera's frame (seated / standing), empty
  chairs, phone users and groups. The engine uses the count as the head-count reading and turns phone users the
  local AI missed into alerts.

The local models still do the frame-by-frame work (Claude takes seconds per image and costs money per call).
Answers are strict JSON (structured outputs). Images leave the device: they are sent to the Anthropic API.
"""
from __future__ import annotations

import base64
import json
import logging
import threading
import time

import cv2
import numpy as np

log = logging.getLogger(__name__)

MODEL = "claude-opus-5-5"
PRICE_IN, PRICE_OUT = 4.0 / 1e6, 20.0 / 1e6       # USD per token, Claude Opus 5.5
MAX_SIDE = 1568                                    # longer side Claude reads without downscaling

_BOX = {"type": "array", "items": {"type": "integer"}, "description": "[x1, y1, x2, y2], 0-1000 of the image"}
AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "people_in_frame": {"type": "integer", "description": "every person visible, even partly"},
        "seated": {"type": "integer"},
        "standing_or_walking": {"type": "integer"},
        "empty_chairs": {"type": "integer", "description": "office chairs at desks with nobody sitting on them"},
        "phone_users": {"type": "array", "items": {
            "type": "object",
            "properties": {"box": _BOX, "confidence": {"type": "number"},
                           "how": {"type": "string", "description": "e.g. typing on it, call at the ear, looking at it"}},
            "required": ["box", "confidence", "how"], "additionalProperties": False}},
        "groups": {"type": "array", "items": {
            "type": "object", "properties": {"size": {"type": "integer"}, "box": _BOX},
            "required": ["size", "box"], "additionalProperties": False}},
        "chairs": {"type": "array", "items": {
            "type": "object", "properties": {"box": _BOX, "occupied": {"type": "boolean"}},
            "required": ["box", "occupied"], "additionalProperties": False}},
        "notes": {"type": "string", "description": "one short sentence, or empty"},
    },
    "required": ["people_in_frame", "seated", "standing_or_walking", "empty_chairs", "phone_users", "groups", "chairs",
                 "notes"],
    "additionalProperties": False,
}
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {"confirmed": {"type": "boolean"}, "confidence": {"type": "number"},
                   "reason": {"type": "string", "description": "one short sentence"}},
    "required": ["confirmed", "confidence", "reason"],
    "additionalProperties": False,
}

SYSTEM = ("You check the output of an on-premises CCTV analytics system in an office. You get still frames from a "
          "fixed camera. Judge only what is visible; when something is not clearly visible, say so through a lower "
          "confidence instead of guessing. Confidence is a number from 0 to 1.")

AUDIT_PROMPT = (
    "Look at this office camera frame and report:\n"
    "- people_in_frame: every person visible (include people partly hidden by monitors or chairs);\n"
    "- seated and standing_or_walking (they add up to people_in_frame);\n"
    "- empty_chairs: office chairs at desks that nobody is sitting on;\n"
    "- phone_users: each person actively using a mobile phone right now - holding it in the hand and looking at "
    "or typing on it, or holding it at the ear. A phone lying on the desk, a computer mouse, glasses, a pen or a "
    "cup is NOT phone use. Give the person's box;\n"
    "- groups: 3 or more people standing or sitting together talking (not just neighbours working at their desks);\n"
    "- chairs: every office chair at the desks, including chairs in the back rows that are partly hidden behind desk "
    "dividers (often only the top of the backrest shows) and chairs someone is sitting on; not divider panels, "
    "monitors or bags. A tight box around the visible part of each chair, and whether someone is sitting on it.\n"
    "Boxes are [x1, y1, x2, y2] in 0-1000 of the image width/height.")

VERIFY_PROMPTS = {
    "mobile_phone_usage": (
        "The local AI flagged the person in the RED box as using a mobile phone. The second image is a close-up of "
        "that person. Confirm only if they are clearly using a phone right now: holding it in the hand and looking "
        "at or typing on it, or holding it at the ear. Not phone use: a phone lying on the desk, a mouse, glasses, "
        "a pen, a cup, a remote, typing on a keyboard."),
    "away_from_desk": (
        "The local AI says the desk in the RED box has been left empty (the person who sits there is away). The "
        "second image is a close-up. Confirm if nobody is sitting at that desk now."),
    "office_grouping": (
        "The local AI flagged the people in the RED box as a group standing or sitting together talking. The "
        "second image is a close-up. Confirm if 3 or more people are gathered together there (not just neighbours "
        "each working at their own desk)."),
}
VERIFY_CODES = set(VERIFY_PROMPTS)


def _jpeg(img: np.ndarray, max_side: int, quality: int = 85) -> str:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.standard_b64encode(buf.tobytes()).decode()


def _image(b64: str) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}


class ClaudeVision:
    def __init__(self, api_key: str, model: str = MODEL, timeout: float = 60.0):
        import anthropic
        self.anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=api_key, timeout=timeout, max_retries=2)
        self.model = model
        self.lock = threading.Lock()
        self.stats = {"calls": 0, "errors": 0, "inputTokens": 0, "outputTokens": 0, "costUsd": 0.0,
                      "lastError": None, "lastLatencyMs": None}

    def _ask(self, content: list, schema: dict, max_tokens: int = 4000) -> dict:
        t0 = time.monotonic()
        try:
            r = self.client.beta.messages.create(
                model=self.model, max_tokens=max_tokens,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
                system=SYSTEM, messages=[{"role": "user", "content": content}])
        except self.anthropic.APIError as e:
            with self.lock:
                self.stats["errors"] += 1
                self.stats["lastError"] = f"{type(e).__name__}: {str(e)[:200]}"
            raise
        with self.lock:
            u = r.usage
            self.stats["calls"] += 1
            self.stats["inputTokens"] += u.input_tokens
            self.stats["outputTokens"] += u.output_tokens
            self.stats["costUsd"] = round(self.stats["costUsd"] + u.input_tokens * PRICE_IN + u.output_tokens * PRICE_OUT, 4)
            self.stats["lastLatencyMs"] = int((time.monotonic() - t0) * 1000)
        if r.stop_reason == "refusal":
            raise RuntimeError("Claude declined to answer")
        if r.stop_reason == "max_tokens":
            raise RuntimeError("Claude's answer was cut off")
        text = next(b.text for b in r.content if b.type == "text")
        self.stats["lastError"] = None
        return json.loads(text)

    def audit(self, frame: np.ndarray) -> dict:
        return self._ask([_image(_jpeg(frame, MAX_SIDE)), {"type": "text", "text": AUDIT_PROMPT}], AUDIT_SCHEMA)

    def verify(self, code: str, frame: np.ndarray, box) -> dict:
        """`box` normalised (x1, y1, x2, y2) of the person / desk / group the alert is about."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
        marked = frame.copy()
        cv2.rectangle(marked, (x1, y1), (x2, y2), (0, 0, 255), max(3, w // 400))
        bw, bh = x2 - x1, y2 - y1
        cx1, cy1 = max(0, x1 - bw // 3), max(0, y1 - bh // 4)
        cx2, cy2 = min(w, x2 + bw // 3), min(h, y2 + bh // 4)
        crop = frame[cy1:cy2, cx1:cx2]
        content = [_image(_jpeg(marked, MAX_SIDE)), _image(_jpeg(crop, 1024, 90)),
                   {"type": "text", "text": VERIFY_PROMPTS[code]}]
        return self._ask(content, VERDICT_SCHEMA, max_tokens=2000)
