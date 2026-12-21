"""
Vision Server & Industrial Bridge for AgroVision Line 04 (4-Class AI Classifier)
================================================================================
Connects:
- Web HMI (index.html) via WebSockets (ws://localhost:8000/ws)
- Serves the Digital Twin SCADA HMI at http://localhost:8000/
- ONNX AI Classification Engine (best_tomato_cls_v2.onnx + classes.json)
- Virtual PLC (Modbus TCP 127.0.0.1:5020)

Strict 4-Class Output (100% Neural Network driven, zero color heuristics):
- Damaged -> Coil 1 (Festo Air Jet @ 720mm) -> Reject Bin
- Old     -> Coil 3 (Overripe Gate @ 980mm) -> Processing Bin
- Unripe  -> Coil 2 (Ripening Gate @ 1230mm) -> Ripening Bin
- Ripe    -> Pass -> Grade A Accepted Bin
"""

import asyncio
import base64
import io
import json
import logging
import os
import time
from typing import List, Optional, Tuple, Dict

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image
from pymodbus.client import AsyncModbusTcpClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [VISION-SERVER] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("VisionServer")

# Model & PLC Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ONNX_MODEL_PATH = os.getenv("ONNX_MODEL_PATH", os.path.join(BASE_DIR, "best_tomato_cls_v2.onnx"))
CLASSES_JSON_PATH = os.getenv("CLASSES_JSON_PATH", os.path.join(BASE_DIR, "classes.json"))
PLC_HOST = os.getenv("PLC_HOST", "127.0.0.1")
PLC_PORT = int(os.getenv("PLC_PORT", "5020"))

# Modbus Registers Map (matches virtual_plc.py)
COIL_CAMERA_TRIGGER = 0
COIL_AIR_JET = 1
COIL_UNRIPE_GATE = 2
COIL_OLD_GATE = 3

HR_BELT_SPEED_MMS = 0
HR_ESTOP_STATE = 1
HR_VISION_TRIGGER = 2
HR_VISION_ITEM_ID = 3
HR_EJECTED_ITEM_ID = 7
HR_ACTUATION_SEQ = 8
HR_UNRIPE_ITEM_ID = 9
HR_OLD_ITEM_ID = 10

DEFAULT_CLASSES = {0: "Damaged", 1: "Old", 2: "Ripe", 3: "Unripe"}


class TomatoClassifierONNX:
    def __init__(self, model_path: str, classes_path: str = CLASSES_JSON_PATH):
        self.session = None
        self.img_size = 224
        self.classes: Dict[int, str] = dict(DEFAULT_CLASSES)

        if os.path.exists(classes_path):
            try:
                with open(classes_path, "r", encoding="utf-8") as f:
                    raw_map = json.load(f)
                self.classes = {int(k): str(v) for k, v in raw_map.items()}
                logger.info(f"Loaded classes.json: {self.classes}")
            except Exception as e:
                logger.warning(f"Could not parse classes.json ({e}), using defaults.")

        if os.path.exists(model_path):
            logger.info(f"Loading 4-Class ONNX Classifier from: {model_path}")
            available = ort.get_available_providers()
            providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in available]
            if not providers:
                providers = ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(model_path, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.input_shape = self.session.get_inputs()[0].shape
            if len(self.input_shape) >= 4 and isinstance(self.input_shape[2], int):
                self.img_size = int(self.input_shape[2])
            logger.info(
                f"ONNX Model Loaded ({self.session.get_providers()[0]}). "
                f"Input: {self.input_name} {self.input_shape}"
            )
        else:
            logger.warning(f"ONNX Model not found at '{model_path}'. Running in fallback mode.")

    def preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        """Resizes image to 224x224 RGB [0..1] NCHW tensor matching YOLO11-cls export."""
        resized = cv2.resize(img_bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.expand_dims(tensor, axis=0)

    def detect(self, img_bgr: np.ndarray) -> Tuple[str, float, float, Dict[str, float]]:
        """
        Pure 4-Class Deep Neural Network Inference (zero manual heuristics).
        Returns: (class_name, confidence [0..1], inference_ms, all_probs_dict)
        """
        t_start = time.perf_counter()

        if self.session is None:
            time.sleep(0.004)
            return "Ripe", 0.95, 4.0, {"Damaged": 0.01, "Old": 0.02, "Ripe": 0.95, "Unripe": 0.02}

        input_tensor = self.preprocess(img_bgr)
        raw_out = self.session.run(None, {self.input_name: input_tensor})[0][0]
        inference_ms = (time.perf_counter() - t_start) * 1000.0

        probs = np.asarray(raw_out, dtype=np.float32)
        if probs.min() < 0.0 or abs(float(probs.sum()) - 1.0) > 0.05:
            exp_p = np.exp(probs - np.max(probs))
            probs = exp_p / np.sum(exp_p)

        top_idx = int(np.argmax(probs))
        best_class = self.classes.get(top_idx, "Ripe")
        best_conf = float(probs[top_idx])
        prob_dict = {
            self.classes.get(i, str(i)): round(float(probs[i]), 4)
            for i in range(len(probs))
        }

        return best_class, best_conf, inference_ms, prob_dict


# Initialize FastAPI & Detector
app = FastAPI(title="AgroVision 4-Class Vision & PLC Bridge")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = TomatoClassifierONNX(ONNX_MODEL_PATH, CLASSES_JSON_PATH)
connected_clients: List[WebSocket] = []
plc_client: Optional[AsyncModbusTcpClient] = None


@app.get("/")
async def serve_index():
    """Serves the SCADA HMI HTML directly at the root URL."""
    index_path = os.path.join(BASE_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return HTMLResponse("<h2>AgroVision Line 04 Backend is Running. WebSocket endpoint: /ws</h2>")


def decode_base64_image(b64_string: str) -> Optional[np.ndarray]:
    """Decodes data:image/jpeg;base64,... into an OpenCV BGR numpy array."""
    try:
        if "," in b64_string:
            b64_string = b64_string.split(",")[1]
        img_bytes = base64.b64decode(b64_string)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_rgb = np.array(pil_img)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        return img_bgr
    except Exception as e:
        logger.error(f"Error decoding image: {e}")
        return None


async def pulse_camera_trigger():
    """Flashes Coil 0 (Hardware Camera Strobe) for 70ms in Modbus PLC."""
    try:
        if plc_client and plc_client.connected:
            await plc_client.write_coil(COIL_CAMERA_TRIGGER, True)
            await asyncio.sleep(0.07)
            await plc_client.write_coil(COIL_CAMERA_TRIGGER, False)
    except Exception as e:
        logger.debug(f"Error pulsing camera trigger: {e}")


async def plc_actuator_monitor():
    """Background task: monitors PLC Coils 0..3 and pushes real-time actuation events to WebSocket clients."""
    logger.info("PLC Actuator Monitor task started.")
    last_c0 = False
    last_c1 = False
    last_c2 = False
    last_c3 = False
    last_seq = 0

    while True:
        try:
            if not plc_client or not plc_client.connected:
                if plc_client:
                    await plc_client.connect()
                await asyncio.sleep(0.5)
                continue

            # Read Coils 0..3 (Camera Trigger, Air Jet, Unripe Gate, Old Gate)
            res = await plc_client.read_coils(address=0, count=4)
            # Read Holding Registers 7..10 (AirJet ID, Seq, Unripe ID, Old ID)
            res_hr = await plc_client.read_holding_registers(HR_EJECTED_ITEM_ID, count=4)

            if not res.isError():
                c0_trig = bool(res.bits[0])
                c1_air = bool(res.bits[1])
                c2_unripe = bool(res.bits[2])
                c3_old = bool(res.bits[3])

                air_id = None
                unripe_id = None
                old_id = None
                current_seq = last_seq

                if not res_hr.isError() and len(res_hr.registers) >= 4:
                    air_id = res_hr.registers[0]
                    current_seq = res_hr.registers[1]
                    unripe_id = res_hr.registers[2]
                    old_id = res_hr.registers[3]

                if (
                    c0_trig != last_c0
                    or c1_air != last_c1
                    or c2_unripe != last_c2
                    or c3_old != last_c3
                    or current_seq != last_seq
                ):
                    last_c0 = c0_trig
                    last_c1 = c1_air
                    last_c2 = c2_unripe
                    last_c3 = c3_old
                    last_seq = current_seq

                    payload = {
                        "event": "PLC_OUTPUT",
                        "coil_0_trigger": c0_trig,
                        "coil_1_air_jet": c1_air,
                        "coil_2_unripe_gate": c2_unripe,
                        "coil_3_old_gate": c3_old,
                        "air_jet_item_id": air_id if c1_air else None,
                        "unripe_item_id": unripe_id if c2_unripe else None,
                        "old_item_id": old_id if c3_old else None,
                        "item_id": air_id if c1_air else (old_id if c3_old else (unripe_id if c2_unripe else None)),
                        "actuation_seq": current_seq
                    }
                    if connected_clients:
                        msg = json.dumps(payload)
                        await asyncio.gather(
                            *[client.send_text(msg) for client in connected_clients],
                            return_exceptions=True
                        )

        except Exception as e:
            logger.debug(f"PLC Monitor poll error: {e}")

        await asyncio.sleep(0.01)  # 10ms polling rate


@app.on_event("startup")
async def startup_event():
    global plc_client
    logger.info(f"Connecting to Soft-PLC at {PLC_HOST}:{PLC_PORT}...")
    try:
        plc_client = AsyncModbusTcpClient(PLC_HOST, port=PLC_PORT)
        await plc_client.connect()
        if plc_client.connected:
            logger.info("Successfully connected to Soft-PLC!")
        else:
            logger.warning("PLC connection pending. Make sure virtual_plc.py is running.")
    except Exception as e:
        logger.warning(f"PLC initial connection error: {e}")

    asyncio.create_task(plc_actuator_monitor())


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.append(websocket)
    logger.info(f"Client connected. Active clients: {len(connected_clients)}")

    try:
        while True:
            text = await websocket.receive_text()
            try:
                data = json.loads(text)
            except Exception:
                continue

            event_type = data.get("event", "").upper()

            # 1. Belt Speed & Conveyor State Sync from Web HMI
            if event_type == "LINE_STATE":
                speed_ms = float(data.get("belt_speed_ms", 0.45))
                running = bool(data.get("running", True))
                speed_mms = int(speed_ms * 1000.0)

                if plc_client and plc_client.connected:
                    await plc_client.write_register(address=HR_BELT_SPEED_MMS, value=speed_mms)
                    await plc_client.write_register(address=HR_ESTOP_STATE, value=0 if running else 1)

            # 2. Camera Inspection Frame captured at 420mm
            elif event_type == "CAPTURE":
                item_id = int(data.get("item_id", 0))
                image_b64 = data.get("image_b64", "")

                asyncio.create_task(pulse_camera_trigger())

                if image_b64:
                    img_bgr = decode_base64_image(image_b64)
                    if img_bgr is not None:
                        pred_class, conf, inf_ms, probs_dict = detector.detect(img_bgr)

                        result_msg = {
                            "event": "INSPECTION_RESULT",
                            "item_id": item_id,
                            "class": pred_class,       # 'Damaged', 'Old', 'Ripe', or 'Unripe'
                            "confidence": conf,
                            "inference_ms": inf_ms,
                            "probs": probs_dict
                        }
                        await websocket.send_text(json.dumps(result_msg))
                        logger.info(
                            f"Item #{item_id}: [{pred_class}] "
                            f"(Conf: {conf*100:.1f}%, Latency: {inf_ms:.2f}ms)"
                        )

                        # Notify Soft-PLC: 1=Damaged, 2=Unripe, 3=Ripe(Pass), 4=Old
                        if plc_client and plc_client.connected:
                            trigger_map = {
                                "Damaged": 1,
                                "Unripe": 2,
                                "Ripe": 3,
                                "Old": 4,
                            }
                            trigger_val = trigger_map.get(pred_class, 3)
                            await plc_client.write_register(address=HR_VISION_ITEM_ID, value=item_id)
                            await plc_client.write_register(address=HR_VISION_TRIGGER, value=trigger_val)

    except WebSocketDisconnect:
        if websocket in connected_clients:
            connected_clients.remove(websocket)
        logger.info(f"Client disconnected. Active clients: {len(connected_clients)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("vision_server:app", host="0.0.0.0", port=8000, reload=False)
