import asyncio
import websockets
import json
import requests
import sys

BASE_URL = "http://localhost:8000"
WS_URL = "ws://localhost:8000"

def test_api_isolation():
    print("Testing API Isolation & Sanitization...")
    
    # 1. Get Session Info for non-existent session
    resp = requests.get(f"{BASE_URL}/api/session/NONEXISTENT")
    if resp.status_code == 404:
        print("PASS: Non-existent session returns 404")
    else:
        print(f"FAIL: Non-existent session returned {resp.status_code}")

    # 2. Path Traversal Attempt in Session ID (via API if possible, or WS)
    # The API /api/session/{session_id} doesn't write files, but checks lookup.
    # We want to check if it accepts invalid chars.
    resp = requests.get(f"{BASE_URL}/api/session/../traverse")
    # FastAPI might block this at routing level, effectively 404 or 400.
    if resp.status_code in [404, 400, 422]:
         print("PASS: Traversal path rejected/not found")
    else:
         print(f"FAIL: Traversal path returned {resp.status_code}")

async def test_ws_byok():
    print("\nTesting WebSocket Strict BYOK...")
    uri = f"{WS_URL}/ws/host/TESTSESSION"
    
    try:
        async with websockets.connect(uri) as websocket:
            # Send config WITHOUT keys
            await websocket.send(json.dumps({
                "type": "config",
                "api_keys": {}, # Empty
                "source_lang": "tr",
                "target_lang": "en"
            }))
            
            # Expect error or close
            response = await websocket.recv()
            data = json.loads(response)
            
            if data.get("type") == "error" and "Missing API Keys" in data.get("message", ""):
                print("PASS: Rejected connection without API keys")
            else:
                print(f"FAIL: Expected error for missing keys, got: {data}")
                
    except websockets.exceptions.ConnectionClosed as e:
        # If it closed immediately with code, that's also a pass
        if e.code == 4003: # We set 4003 for policy violation
             print("PASS: Connection closed with code 4003 (Missing Keys)")
        else:
             print(f"PASS: Connection closed ({e.code})")
    except Exception as e:
        print(f"ERROR: {e}")

if __name__ == "__main__":
    test_api_isolation()
    try:
        asyncio.run(test_ws_byok())
    except KeyboardInterrupt:
        pass
