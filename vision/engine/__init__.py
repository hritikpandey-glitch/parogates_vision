"""Event engine: runs the cameras and AI events the cloud's /edge/config enables, reports to /edge/incidents.

Modules: geometry (zones, lines, schedules), rules (confirmation, cooldown, counters), handlers
(EVENT_HANDLERS), streams (GStreamer decoders), edge (cloud client), config_sync, spool + uploader,
health (heartbeat, previews, live view, device events), core (the Engine that ties them together).
"""
