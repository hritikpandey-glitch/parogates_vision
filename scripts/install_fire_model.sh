#!/usr/bin/env bash
# Installs the fire / smoke model (YOLOv8n, D-Fire: classes smoke, fire) for the fire_* events and restarts the
# service. Run from anywhere:  bash /mnt/ssd/parogates-vision/scripts/install_fire_model.sh
set -euo pipefail
ROOT=/mnt/ssd/parogates-vision
DL=$ROOT/data/models/fire_dl
DIR=$ROOT/data/models/fire
TRTEXEC=/usr/src/tensorrt/bin/trtexec
mkdir -p "$DIR"
if [ -f "$DL/best.pt" ]; then
  mv "$DL/best.pt" "$DIR/fire_smoke_yolov8n.pt"
  [ -f "$DL/README.md" ] && mv "$DL/README.md" "$DIR/README.md"
  rmdir "$DL" 2>/dev/null || true
fi
cd "$ROOT"

echo "1/3 export to ONNX (CPU)"
YOLO_CONFIG_DIR=$ROOT/data/cache/ultralytics venv/bin/python - <<'EOF'
from ultralytics import YOLO
m = YOLO("data/models/fire/fire_smoke_yolov8n.pt")
print("classes:", m.names)
m.export(format="onnx", imgsz=640, device="cpu", simplify=True, opset=17)
EOF

echo "2/3 build the TensorRT engine (FP16, small workspace: the service keeps running)"
"$TRTEXEC" --onnx="$DIR/fire_smoke_yolov8n.onnx" --saveEngine="$DIR/fire_smoke.plan" --fp16 \
  --memPoolSize=workspace:64M --builderOptimizationLevel=1 >"$DIR/trtexec.log" 2>&1 \
  || { echo "trtexec failed, see $DIR/trtexec.log"; exit 1; }

echo "3/3 add the class names (the engine format the service reads)"
venv/bin/python - <<'EOF'
import json, struct
from pathlib import Path
d = Path("data/models/fire")
meta = json.dumps({"description": "YOLOv8n fire & smoke (D-Fire)", "task": "detect", "imgsz": [640, 640],
                   "names": {"0": "smoke", "1": "fire"}}).encode()
plan = (d / "fire_smoke.plan").read_bytes()
(d / "fire_smoke.engine").write_bytes(struct.pack("<I", len(meta)) + meta + plan)
(d / "fire_smoke.plan").unlink()
print("wrote", d / "fire_smoke.engine")
EOF

echo "restarting the service"
sudo systemctl restart parogates-vision
echo "done: the log should show 'fire model loaded'"
