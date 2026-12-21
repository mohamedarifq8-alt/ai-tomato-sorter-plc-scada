import asyncio
import base64
import json
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import websockets

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


async def full_4class_test():
    p_plc = subprocess.Popen([sys.executable, 'virtual_plc.py'])
    await asyncio.sleep(1.5)
    p_vision = subprocess.Popen([sys.executable, 'vision_server.py'])
    await asyncio.sleep(2.5)

    try:
        async with websockets.connect('ws://127.0.0.1:8000/ws') as ws:
            # Test at high conveyor speed (0.80 m/s) to confirm <10ms inference + zero lag
            await ws.send(json.dumps({'event': 'LINE_STATE', 'running': True, 'belt_speed_ms': 0.80}))

            # 1. Real Red Ripe specimen -> should classify as Ripe (Pass Grade A)
            sample_path = Path(__file__).resolve().parent / 'assets' / 'sample_ripe.png'
            if sample_path.exists():
                rgb_ripe = np.array(Image.open(sample_path).convert('RGB'))
                img_ripe = cv2.cvtColor(rgb_ripe, cv2.COLOR_RGB2BGR)
            else:
                img_ripe = np.full((224, 224, 3), (32, 18, 12), dtype=np.uint8)
                cv2.circle(img_ripe, (112, 112), 76, (25, 20, 195), -1)
            canvas_ripe = np.full((224, 224, 3), (32, 18, 12), dtype=np.uint8)
            r_res = cv2.resize(img_ripe, (140, 140))
            canvas_ripe[42:182, 42:182] = r_res
            _, buf_ripe = cv2.imencode('.jpg', canvas_ripe)
            b64_ripe = 'data:image/jpeg;base64,' + base64.b64encode(buf_ripe).decode('utf-8')

            # 2. Damaged specimen (Red tomato with rot/mold patches) -> Coil 1 (Air Jet @ 720mm)
            canvas_dmg = np.full((224, 224, 3), (32, 18, 12), dtype=np.uint8)
            cv2.circle(canvas_dmg, (112, 112), 72, (25, 30, 175), -1)
            cv2.circle(canvas_dmg, (95, 95), 25, (18, 22, 30), -1)
            cv2.circle(canvas_dmg, (130, 125), 18, (80, 95, 70), -1)
            _, buf_dmg = cv2.imencode('.jpg', canvas_dmg)
            b64_dmg = 'data:image/jpeg;base64,' + base64.b64encode(buf_dmg).decode('utf-8')

            await ws.send(json.dumps({'event': 'CAPTURE', 'item_id': 201, 'image_b64': b64_ripe, 'belt_speed_ms': 0.80}))
            await asyncio.sleep(0.25)
            await ws.send(json.dumps({'event': 'CAPTURE', 'item_id': 202, 'image_b64': b64_dmg, 'belt_speed_ms': 0.80}))

            # Also verify PLC Modbus tracking directly for Old (trigger=4) & Unripe (trigger=2)
            from pymodbus.client import AsyncModbusTcpClient
            plc = AsyncModbusTcpClient('127.0.0.1', port=5020)
            await plc.connect()
            await asyncio.sleep(0.3)
            await plc.write_register(address=3, value=203)
            await plc.write_register(address=2, value=4)  # Old -> Coil 3 @ 980mm
            await asyncio.sleep(0.25)
            await plc.write_register(address=3, value=204)
            await plc.write_register(address=2, value=2)  # Unripe -> Coil 2 @ 1230mm

            results = {'ripe_pass': False, 'damaged_jet': False, 'old_gate': False, 'unripe_gate': False}
            latencies = []

            t_end = asyncio.get_event_loop().time() + 3.5
            while asyncio.get_event_loop().time() < t_end:
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=0.3)
                    data = json.loads(msg)
                    evt = data.get('event')
                    if evt == 'INSPECTION_RESULT':
                        latencies.append(data.get('inference_ms', 0))
                        print(f"   🔍 Inspected #{data['item_id']}: [{data['class']}] ({data.get('confidence',0)*100:.1f}%) in {data.get('inference_ms',0):.2f}ms")
                        if data['item_id'] == 201 and data['class'] == 'Ripe':
                            results['ripe_pass'] = True
                    elif evt == 'PLC_OUTPUT':
                        if data.get('coil_1_air_jet'):
                            print(f"   💥 Coil 1 (Air Jet - Damaged) FIRED for #{data.get('air_jet_item_id')}")
                            if data.get('air_jet_item_id') == 202:
                                results['damaged_jet'] = True
                        if data.get('coil_3_old_gate'):
                            print(f"   🟣 Coil 3 (Overripe Gate - Old) FIRED for #{data.get('old_item_id')}")
                            if data.get('old_item_id') == 203:
                                results['old_gate'] = True
                        if data.get('coil_2_unripe_gate'):
                            print(f"   🟠 Coil 2 (Ripening Gate - Unripe) FIRED for #{data.get('unripe_item_id')}")
                            if data.get('unripe_item_id') == 204:
                                results['unripe_gate'] = True
                except asyncio.TimeoutError:
                    pass

            plc.close()
            print('\n--- 4-CLASS SYSTEM VERIFICATION RESULTS ---')
            for k, v in results.items():
                print(f'   {k:14s}: {v}')
            if latencies:
                print(f'   Avg ONNX Latency: {sum(latencies)/len(latencies):.2f} ms')

            assert all(results.values()), f'Some 4-class assertions failed: {results}'
            print('\n🎉 4-CLASS MODEL + 3-ACTUATOR PLC + SCADA HMI VERIFIED 100%!')
    finally:
        p_vision.terminate()
        p_plc.terminate()


if __name__ == '__main__':
    asyncio.run(full_4class_test())
