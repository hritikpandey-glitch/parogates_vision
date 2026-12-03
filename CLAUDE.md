# Parogates Vision (edge AI device)

Read `progress.txt` first: system overview, structure, cloud contract, events, history, current state,
future scope and the owner's rules.

Key rules:
- Never print, log or commit secrets (`.env.secrets`, camera passwords, licence key) or `data/` (face data).
- The cloud is a separate system: never change it; write a prompt for the cloud's Claude instead.
  Do not change the edge API contract.
- After a change: `venv/bin/python -m pytest -q tests/`, restart `parogates-vision`, check logs and the
  live result.
- Ask before adding a new model or a large dependency.
