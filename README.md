## AI Process API

A FastAPI service that performs object detection with YOLO and falls back to Gemini if detection confidence is low. It assigns a 0–10 threat score, recommends whether to report to the operator, and suggests soft/hard kill options.

### Run
- Install deps (examples):
  - `pip install fastapi uvicorn ultralytics requests pyyaml google-genai`
- Set API key (PowerShell):
  - `$env:GOOGLE_API_KEY = 'YOUR_KEY'`
- Start server:
  - `uvicorn ai-process.main:app --reload`

### Endpoint
- POST `/process-location`

Request (JSON):
```json
{
  "image_url": "https://example.com/sample.jpg",
  "location_name": "Base Alpha",
  "location_coordinates": "28.6139, 77.2090",
  "date": "2025-10-30",
  "time": "14:00:00"
}
```

Behavior:
- Downloads the image from `image_url`.
- Runs YOLO (`ai-process/model/best.pt`). If best detection confidence > 0.5:
  - Uses YOLO class to set `threat_score`, `description`, and soft/hard kill.
- Otherwise falls back to Gemini (`gemini-2.5-flash`) to produce:
  - `gemini_label`, `threat_score`, `description`, `soft_kill`, `hard_kill`.
- If `threat_score >= 8` (or the class is a jet/large military aircraft), the response sets `recommend_report: true`.

Response (fields):
- `status`: "success" | "error"
- `confidence`: YOLO best confidence (float)
- `label`: class name (YOLO) or class id if YOLO label unavailable
- `threat_score`: 0–10 integer (YOLO mapping or Gemini result)
- `recommend_report`: boolean
- `description`: short reason
- `soft_kill`: recommended non-kinetic/low-collateral options
- `hard_kill`: recommended escalation/kinetic path
- `fallback_used`: boolean (true if Gemini fallback used)
- `gemini_label`: concise label from Gemini when fallback used
- `source`: "yolo" | "gemini"

Example (YOLO confident):
```json
{
  "status": "success",
  "confidence": 0.83,
  "label": "drone",
  "threat_score": 7,
  "recommend_report": false,
  "description": "Warning: Drone detected. Potential for recon or payload.",
  "soft_kill": "RF jammer, GPS spoofing, net gun, interceptor drone, drone capture, signal hijacking",
  "hard_kill": "projectile net, anti-drone gun, interceptor drone, laser system, water cannon",
  "fallback_used": false,
  "gemini_label": "",
  "source": "yolo"
}
```

Example (Gemini fallback):
```json
{
  "status": "success",
  "confidence": 0.31,
  "label": 23,
  "threat_score": 9,
  "recommend_report": true,
  "description": "High threat: Fast, armed military or large aircraft detected.",
  "soft_kill": "none",
  "hard_kill": "operator escalation (air defense command)",
  "fallback_used": true,
  "gemini_label": "F16",
  "source": "gemini"
}
```

### Threat and Actions Policy
- Birds: threat_score 0, soft_kill none, hard_kill none.
- Drones: threat_score ~7, soft_kill includes jammers/spoofing/interceptor; hard_kill includes nets/anti-drone guns/laser/water cannon.
- Jets and large military aircraft (e.g., F-series, B-series, etc.):
  - Always `recommend_report: true`.
  - `soft_kill`: none.
  - `hard_kill`: "operator escalation (air defense command)".

Notes:
- Class-to-threat scores are configurable in `main.py` (see `THREAT_SCORES`).
- Expanded soft/hard kill recommendations are defined in `SOFT_KILL_OPTIONS` and `HARD_KILL_OPTIONS`.
- Gemini requires `GOOGLE_API_KEY`. If unavailable, fallback fields may be empty.

Operator DB logging
-------------------
This service can write operator-facing logs into a MongoDB Atlas (cloud) instance. To enable this, set the following environment variables (PowerShell examples):

```powershell
$env:MONGO_URI = 'your-mongodb-connection-string'
# Optional: database and collection names (defaults shown)
$env:OPERATOR_DB = 'operator'
$env:OPERATOR_COLLECTION = 'reports'
```

The service will also accept the `MONOG_URI` env var name (common typo in existing `.env`) for backward compatibility. If a Mongo URI is present the server will attempt a best-effort insert of each report and include the operator-log outcome in the HTTP response.
