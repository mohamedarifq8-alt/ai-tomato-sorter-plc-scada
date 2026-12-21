"""
Virtual PLC (Soft-PLC) for AgroVision Line 04 - 4-Class Automated Tomato Sorting Line
=====================================================================================
Simulates an industrial Siemens S7-1200 running Modbus TCP on 127.0.0.1:5020.
Features:
- 10ms Scan Cycle (100 Hz high-speed execution loop).
- Connected directly to Modbus TCP registers via AsyncModbusTcpClient.
- Virtual Rotary Encoder distance accumulation: d = v * dt.
- FIFO Item Tracking Queue from Camera (420mm) to 3 Sorting Actuators + Grade A Chute:
  * Station 1: Air Jet Ejector at 720mm (Damaged) -> Coil 1
  * Station 2: Overripe Diverter Gate at 980mm (Old) -> Coil 3
  * Station 3: Ripening Diverter Gate at 1230mm (Unripe) -> Coil 2
  * End of Belt: Grade A Accepted at 1430mm (Ripe) -> Pass
"""

import asyncio
import logging
import os
import time
from typing import List, Dict, Any

from pymodbus.client import AsyncModbusTcpClient
from pymodbus.server import StartAsyncTcpServer
from pymodbus.simulator import DataType, SimData, SimDevice

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [VIRTUAL-PLC] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("VirtualPLC")

# Conveyor Station Constants (Matching index.html)
CAMERA_X_MM = 420.0
AIR_JET_X_MM = 720.0       # 300 mm downstream from camera (Damaged)
OLD_GATE_X_MM = 980.0      # 560 mm downstream from camera (Old / Overripe)
UNRIPE_GATE_X_MM = 1230.0  # 810 mm downstream from camera (Unripe)
BELT_END_X_MM = 1430.0     # Grade A Ripe discharge

# Modbus Registers Map
# Coils:
COIL_CAMERA_TRIGGER = 0  # 0: Hardware camera trigger
COIL_AIR_JET = 1         # 1: Fast Pneumatic Air Jet (Damaged)
COIL_UNRIPE_GATE = 2     # 2: Ripening Diverter Gate (Unripe)
COIL_OLD_GATE = 3        # 3: Overripe Diverter Gate (Old)
COIL_LINE_RUNNING = 4    # 4: Conveyor Running status

# Holding Registers:
HR_BELT_SPEED_MMS = 0    # Speed in mm/s (e.g., 450 for 0.45 m/s)
HR_ESTOP_STATE = 1       # 0 = Normal, 1 = Emergency Stop
HR_VISION_TRIGGER = 2    # 0 = Idle, 1 = Damaged, 2 = Unripe, 3 = Ripe (Pass), 4 = Old
HR_VISION_ITEM_ID = 3    # Item ID from vision system
HR_ENCODER_POS_MM = 4    # Virtual encoder position (lower 16-bit)
HR_TOTAL_INSPECTED = 5   # Total items counter
HR_TOTAL_REJECTED = 6    # Total items ejected counter
HR_EJECTED_ITEM_ID = 7   # Target Item ID for Coil 1 (Air Jet)
HR_ACTUATION_SEQ = 8     # Monotonic actuation counter for reliable edge detection
HR_UNRIPE_ITEM_ID = 9    # Target Item ID for Coil 2 (Unripe Gate)
HR_OLD_ITEM_ID = 10      # Target Item ID for Coil 3 (Old Gate)

PLC_BIND_HOST = os.getenv("PLC_BIND_HOST", "127.0.0.1")
PLC_CLIENT_HOST = "127.0.0.1" if PLC_BIND_HOST in ("0.0.0.0", "::", "") else PLC_BIND_HOST
PLC_PORT = int(os.getenv("PLC_PORT", "5020"))


class VirtualPLCController:
    def __init__(self, host: str = PLC_CLIENT_HOST, port: int = PLC_PORT, scan_period_s: float = 0.01):
        self.host = host
        self.port = port
        self.scan_period_s = scan_period_s  # 10ms (100Hz)
        self.client = AsyncModbusTcpClient(self.host, port=self.port)

        # FIFO Tracking Queue: items traveling between Camera and Actuators
        self.tracking_queue: List[Dict[str, Any]] = []

        # Independent pulse timers (in seconds)
        self.air_jet_timer = 0.0
        self.old_gate_timer = 0.0
        self.unripe_gate_timer = 0.0

        self.AIR_JET_PULSE_DURATION = 0.130
        self.OLD_GATE_PULSE_DURATION = 0.130
        self.UNRIPE_GATE_PULSE_DURATION = 0.130

        # State tracking
        self.total_distance_mm = 0.0
        self.total_inspected = 0
        self.total_rejected = 0
        self.actuation_seq = 0

    async def scan_cycle(self):
        """High-speed 10ms PLC execution loop communicating directly with Modbus registers."""
        logger.info("PLC Logic Scan Cycle connecting to Modbus server...")
        while not self.client.connected:
            await self.client.connect()
            await asyncio.sleep(0.2)
        logger.info("PLC Logic Scan Cycle connected to Modbus Server (10ms / 100Hz)!")

        # Initialize defaults
        await self.client.write_register(HR_BELT_SPEED_MMS, 450)
        await self.client.write_register(HR_ESTOP_STATE, 0)
        await self.client.write_coil(COIL_LINE_RUNNING, True)

        last_time = time.perf_counter()

        while True:
            now = time.perf_counter()
            dt = now - last_time
            last_time = now

            try:
                # 1. Read Inputs from Vision Server via Holding Registers 0..3
                res_hr = await self.client.read_holding_registers(0, count=4)
                if res_hr.isError():
                    await asyncio.sleep(self.scan_period_s)
                    continue

                speed_mms = res_hr.registers[HR_BELT_SPEED_MMS]
                estop_active = bool(res_hr.registers[HR_ESTOP_STATE])
                vision_trigger = res_hr.registers[HR_VISION_TRIGGER]
                item_id = res_hr.registers[HR_VISION_ITEM_ID]

                is_running = (speed_mms > 0) and (not estop_active)

                # 2. Register new classified item at 420mm
                if vision_trigger > 0:
                    self.total_inspected += 1
                    await self.client.write_register(HR_TOTAL_INSPECTED, self.total_inspected & 0xFFFF)

                    # Fast YOLO11-cls (~8ms) + WebSocket/Modbus transport (~15ms total)
                    initial_pos = CAMERA_X_MM + (speed_mms * 0.015)

                    if vision_trigger == 1:  # Damaged -> Air Jet (720mm)
                        self.tracking_queue.append({
                            "id": item_id,
                            "type": "DAMAGED",
                            "pos_mm": initial_pos,
                            "target_mm": AIR_JET_X_MM,
                            "action": "AIR_JET"
                        })
                        logger.info(f"Queued DAMAGED Item #{item_id} -> Air Jet at {AIR_JET_X_MM}mm")

                    elif vision_trigger == 4:  # Old -> Overripe Gate (980mm)
                        self.tracking_queue.append({
                            "id": item_id,
                            "type": "OLD",
                            "pos_mm": initial_pos,
                            "target_mm": OLD_GATE_X_MM,
                            "action": "OLD_GATE"
                        })
                        logger.info(f"Queued OLD Item #{item_id} -> Overripe Gate at {OLD_GATE_X_MM}mm")

                    elif vision_trigger == 2:  # Unripe -> Ripening Gate (1230mm)
                        self.tracking_queue.append({
                            "id": item_id,
                            "type": "UNRIPE",
                            "pos_mm": initial_pos,
                            "target_mm": UNRIPE_GATE_X_MM,
                            "action": "UNRIPE_GATE"
                        })
                        logger.info(f"Queued UNRIPE Item #{item_id} -> Ripening Gate at {UNRIPE_GATE_X_MM}mm")

                    else:  # Ripe (3) -> Grade A Pass
                        logger.info(f"Item #{item_id} passed as RIPE (Grade A). No actuation.")

                    # Reset trigger register
                    await self.client.write_register(HR_VISION_TRIGGER, 0)

                # 3. Virtual Encoder Tracking
                if is_running:
                    distance_step = speed_mms * dt
                    self.total_distance_mm += distance_step
                    await self.client.write_register(HR_ENCODER_POS_MM, int(self.total_distance_mm) & 0xFFFF)

                    remaining_items = []
                    # 20ms lead-time compensation for pneumatic/solenoid actuation
                    lead_dist = speed_mms * 0.020

                    for item in self.tracking_queue:
                        item["pos_mm"] += distance_step

                        if item["action"] == "AIR_JET" and (item["pos_mm"] + lead_dist) >= item["target_mm"]:
                            self.actuation_seq = (self.actuation_seq + 1) & 0xFFFF
                            await self.client.write_register(HR_ACTUATION_SEQ, self.actuation_seq)
                            await self.client.write_register(HR_EJECTED_ITEM_ID, item["id"])
                            await self.client.write_coil(COIL_AIR_JET, True)
                            self.air_jet_timer = self.AIR_JET_PULSE_DURATION
                            self.total_rejected += 1
                            await self.client.write_register(HR_TOTAL_REJECTED, self.total_rejected & 0xFFFF)
                            logger.info(f"⚡ [PLC OUTPUT] Coil 1 (Air Jet - Damaged) FIRED for #{item['id']} at {item['pos_mm']:.1f}mm")

                        elif item["action"] == "OLD_GATE" and (item["pos_mm"] + lead_dist) >= item["target_mm"]:
                            self.actuation_seq = (self.actuation_seq + 1) & 0xFFFF
                            await self.client.write_register(HR_ACTUATION_SEQ, self.actuation_seq)
                            await self.client.write_register(HR_OLD_ITEM_ID, item["id"])
                            await self.client.write_coil(COIL_OLD_GATE, True)
                            self.old_gate_timer = self.OLD_GATE_PULSE_DURATION
                            logger.info(f"⚡ [PLC OUTPUT] Coil 3 (Air Jet 2 - Old) FIRED for #{item['id']} at {item['pos_mm']:.1f}mm")

                        elif item["action"] == "UNRIPE_GATE" and (item["pos_mm"] + lead_dist) >= item["target_mm"]:
                            self.actuation_seq = (self.actuation_seq + 1) & 0xFFFF
                            await self.client.write_register(HR_ACTUATION_SEQ, self.actuation_seq)
                            await self.client.write_register(HR_UNRIPE_ITEM_ID, item["id"])
                            await self.client.write_coil(COIL_UNRIPE_GATE, True)
                            self.unripe_gate_timer = self.UNRIPE_GATE_PULSE_DURATION
                            logger.info(f"⚡ [PLC OUTPUT] Coil 2 (Air Jet 3 - Unripe) FIRED for #{item['id']} at {item['pos_mm']:.1f}mm")

                        elif item["pos_mm"] < BELT_END_X_MM:
                            remaining_items.append(item)

                    self.tracking_queue = remaining_items

                # 4. Solenoid Pulse Timers management
                if self.air_jet_timer > 0:
                    self.air_jet_timer -= dt
                    if self.air_jet_timer <= 0:
                        await self.client.write_coil(COIL_AIR_JET, False)

                if self.old_gate_timer > 0:
                    self.old_gate_timer -= dt
                    if self.old_gate_timer <= 0:
                        await self.client.write_coil(COIL_OLD_GATE, False)

                if self.unripe_gate_timer > 0:
                    self.unripe_gate_timer -= dt
                    if self.unripe_gate_timer <= 0:
                        await self.client.write_coil(COIL_UNRIPE_GATE, False)

            except Exception as e:
                logger.error(f"Error in PLC scan cycle: {e}")

            await asyncio.sleep(self.scan_period_s)


def build_modbus_device():
    """Builds the Modbus SimDevice memory mapping."""
    di = SimData(address=0, values=[False] * 64, datatype=DataType.BITS)
    co = SimData(address=0, values=[False] * 64, datatype=DataType.BITS)
    ir = SimData(address=0, values=[0] * 64, datatype=DataType.REGISTERS)
    hr = SimData(address=0, values=[0] * 64, datatype=DataType.REGISTERS)

    hr.values[HR_BELT_SPEED_MMS] = 450
    hr.values[HR_ESTOP_STATE] = 0

    device = SimDevice(1, ([di], [co], [ir], [hr]))
    return device


async def main():
    bind_host = PLC_BIND_HOST
    client_host = PLC_CLIENT_HOST
    port = PLC_PORT

    device = build_modbus_device()
    plc_controller = VirtualPLCController(host=client_host, port=port, scan_period_s=0.01)

    logger.info(f"Starting 4-Class Modbus TCP Soft-PLC Server on {bind_host}:{port}...")
    logger.info("Coils: [0: Trigger, 1: Air Jet (Damaged @720mm), 2: Unripe Gate (@1230mm), 3: Old Gate (@980mm), 4: Running]")
    logger.info("Holding Registers: [0: Speed, 1: E-STOP, 2: AI Class, 3: Item ID, 7/9/10: Actuator IDs]")

    asyncio.create_task(plc_controller.scan_cycle())
    await StartAsyncTcpServer(context=device, address=(bind_host, port))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Virtual PLC stopped.")
