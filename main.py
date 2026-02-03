"""
DriveAI Backend - ADAS Analysis Server
Analyzes camera frames using OpenAI Vision API for driving safety features
"""

import os
import base64
import json
import time
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="DriveAI ADAS Backend",
    description="AI-powered Advanced Driver Assistance System",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"

class FrameAnalysisRequest(BaseModel):
    image_base64: str
    current_speed_kmh: Optional[float] = None
    timestamp: Optional[int] = None

class ADASWarning(BaseModel):
    type: str
    severity: str  # "info", "warning", "critical"
    message: str
    distance_meters: Optional[float] = None
    speed_limit: Optional[int] = None

class AnalysisResponse(BaseModel):
    success: bool
    warnings: list[ADASWarning]
    detected_objects: list[dict]
    lane_status: str  # "centered", "drifting_left", "drifting_right", "departed"
    traffic_light: Optional[str]  # "red", "yellow", "green", None
    safe_zone_status: str  # "safe", "caution", "danger"
    follow_distance_meters: Optional[float]
    processing_time_ms: int

ADAS_ANALYSIS_PROMPT = """Je bent een geavanceerd ADAS (Advanced Driver Assistance System) AI-systeem.
Analyseer dit dashcam beeld en geef een JSON response met de volgende informatie:

1. **Forward Collision Warning (FCW)**: Schat de afstand tot de voorganger in meters. Bij < 15 meter: "critical", 15-30 meter: "warning", > 30 meter: "safe"

2. **Lane Departure Warning (LDW)**: Analyseer de wegmarkeringen en voertuigpositie.
   - "centered": correct in rijbaan
   - "drifting_left" of "drifting_right": voertuig drijft af
   - "departed": voertuig heeft rijbaan verlaten

3. **Voetganger/Fietserdetectie**: Identificeer alle kwetsbare verkeersdeelnemers met hun geschatte positie en afstand.

4. **Remlichtdetectie**: Geef aan of de remlichten van de voorganger branden.

5. **Verkeerslichtherkenning**: Identificeer verkeerslichten en hun status (rood/geel/groen).

6. **Snelheidsbordherkenning**: Herken eventuele snelheidsborden en geef de limiet.

7. **Obstakeldetectie**: Identificeer onverwachte objecten op de weg (puin, verloren lading, etc.).

8. **Safe Zone Status**: Bereken op basis van alle factoren:
   - "safe" (groen): Veilige situatie
   - "caution" (geel): Verhoogde oplettendheid vereist
   - "danger" (rood): Direct actie vereist

Geef je antwoord ALLEEN als valid JSON in dit exacte formaat:
{
    "warnings": [
        {
            "type": "fcw|ldw|pedestrian|cyclist|brakelight|obstacle|speed_limit",
            "severity": "info|warning|critical",
            "message": "Beschrijving in het Nederlands",
            "distance_meters": null of nummer,
            "speed_limit": null of nummer
        }
    ],
    "detected_objects": [
        {
            "type": "car|truck|motorcycle|bicycle|pedestrian|traffic_light|sign|obstacle",
            "position": "left|center|right",
            "distance_meters": nummer,
            "brake_lights_on": true/false (alleen voor voertuigen)
        }
    ],
    "lane_status": "centered|drifting_left|drifting_right|departed",
    "traffic_light": "red|yellow|green" of null,
    "safe_zone_status": "safe|caution|danger",
    "follow_distance_meters": nummer of null
}"""

async def analyze_frame_with_openai(image_base64: str, current_speed: Optional[float]) -> dict:
    """Send frame to OpenAI Vision API for ADAS analysis"""
    
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=500, detail="OpenAI API key not configured")
    
    speed_context = ""
    if current_speed is not None:
        speed_context = f"\n\nHuidige snelheid van het voertuig: {current_speed} km/h"
    
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "gpt-4o",
        "messages": [
            {
                "role": "system",
                "content": ADAS_ANALYSIS_PROMPT + speed_context
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}",
                            "detail": "high"
                        }
                    },
                    {
                        "type": "text",
                        "text": "Analyseer dit dashcam beeld voor ADAS waarschuwingen."
                    }
                ]
            }
        ],
        "max_tokens": 1500,
        "temperature": 0.1
    }
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(OPENAI_API_URL, headers=headers, json=payload)
        
        if response.status_code != 200:
            raise HTTPException(
                status_code=response.status_code,
                detail=f"OpenAI API error: {response.text}"
            )
        
        result = response.json()
        content = result["choices"][0]["message"]["content"]
        
        # Parse JSON from response
        try:
            # Remove markdown code blocks if present
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            return json.loads(content.strip())
        except json.JSONDecodeError as e:
            # Return safe defaults if parsing fails
            return {
                "warnings": [],
                "detected_objects": [],
                "lane_status": "centered",
                "traffic_light": None,
                "safe_zone_status": "safe",
                "follow_distance_meters": None
            }

@app.get("/")
async def root():
    return {"status": "online", "service": "DriveAI ADAS Backend", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "api_key_configured": bool(OPENAI_API_KEY)}

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_frame(request: FrameAnalysisRequest):
    """
    Analyze a camera frame for ADAS warnings
    
    - **image_base64**: Base64 encoded JPEG image from dashcam
    - **current_speed_kmh**: Current vehicle speed from GPS (optional)
    - **timestamp**: Unix timestamp of frame capture (optional)
    """
    start_time = time.time()
    
    try:
        analysis = await analyze_frame_with_openai(
            request.image_base64,
            request.current_speed_kmh
        )
        
        processing_time = int((time.time() - start_time) * 1000)
        
        # Convert warnings to proper format
        warnings = []
        for w in analysis.get("warnings", []):
            warnings.append(ADASWarning(
                type=w.get("type", "unknown"),
                severity=w.get("severity", "info"),
                message=w.get("message", ""),
                distance_meters=w.get("distance_meters"),
                speed_limit=w.get("speed_limit")
            ))
        
        return AnalysisResponse(
            success=True,
            warnings=warnings,
            detected_objects=analysis.get("detected_objects", []),
            lane_status=analysis.get("lane_status", "centered"),
            traffic_light=analysis.get("traffic_light"),
            safe_zone_status=analysis.get("safe_zone_status", "safe"),
            follow_distance_meters=analysis.get("follow_distance_meters"),
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        processing_time = int((time.time() - start_time) * 1000)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze/quick")
async def quick_analyze(request: FrameAnalysisRequest):
    """
    Quick analysis mode - focuses only on critical warnings (FCW, braking, obstacles)
    Uses a simplified prompt for faster response times
    """
    start_time = time.time()
    
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=500, detail="OpenAI API key not configured")
    
    quick_prompt = """Analyseer dit dashcam beeld SNEL. Focus alleen op:
1. Afstand tot voorganger (meters)
2. Remlichten aan? (ja/nee)
3. Obstakel op de weg? (ja/nee)
4. Gevaarsniveau: safe/caution/danger

Antwoord ALLEEN in JSON:
{"distance":null,"braking":false,"obstacle":false,"status":"safe"}"""

    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "gpt-4o-mini",  # Faster model for quick checks
        "messages": [
            {"role": "system", "content": quick_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{request.image_base64}",
                            "detail": "low"
                        }
                    }
                ]
            }
        ],
        "max_tokens": 100,
        "temperature": 0
    }
    
    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.post(OPENAI_API_URL, headers=headers, json=payload)
        
        if response.status_code != 200:
            raise HTTPException(status_code=response.status_code, detail="API error")
        
        result = response.json()
        content = result["choices"][0]["message"]["content"]
        
        try:
            if "```" in content:
                content = content.split("```")[1].split("```")[0]
                if content.startswith("json"):
                    content = content[4:]
            
            data = json.loads(content.strip())
            processing_time = int((time.time() - start_time) * 1000)
            
            return {
                "success": True,
                "distance_meters": data.get("distance"),
                "braking_detected": data.get("braking", False),
                "obstacle_detected": data.get("obstacle", False),
                "safe_zone_status": data.get("status", "safe"),
                "processing_time_ms": processing_time
            }
        except:
            return {
                "success": False,
                "safe_zone_status": "safe",
                "processing_time_ms": int((time.time() - start_time) * 1000)
            }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
