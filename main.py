from fastapi import FastAPI, HTTPException, UploadFile, File, Query, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import sqlite3
import io
import json
import os
import re
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModel
import pytesseract

# تنظیم مسیر Tesseract برای ویندوز
if os.name == 'nt':
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

app = FastAPI(
    title="Toyota Parts Registry & Authenticator (DINOv2 Powered)",
    description="State-of-the-Art AI for Toyota parts authenticity with One-Click Auto-Verify.",
    version="1.2.0"
)

if not os.path.exists("static"):
    os.makedirs("static")
app.mount("/static", StaticFiles(directory="static"), name="static")

DB_PATH = "toyota_parts_registry.db"

# --- تنظیمات مدل DINOv2 (Lazy Loading) ---
processor = None
model = None

def get_embedding(image_bytes):
    global processor, model
    # لود کردن مدل در اولین درخواست
    if model is None:
        print("Loading DINOv2 Model (This may take a moment on first run)...")
        processor = AutoImageProcessor.from_pretrained('facebook/dinov2-small')
        model = AutoModel.from_pretrained('facebook/dinov2-small')
        model.eval()
        print("DINOv2 Model loaded successfully!")
        
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model(**inputs)
        # استخراج بردار ویژگی از توکن CLS (بردار ۳۸۴ بعدی برای نسخه small)
        embedding = outputs.last_hidden_state[:, 0, :].squeeze().tolist()
    return embedding

def cosine_similarity(v1, v2):
    v1 = np.array(v1)
    v2 = np.array(v2)
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

# --- مدل‌های داده ---
class PartOut(BaseModel):
    id: int
    part_number_current: str
    part_name: str
    category: str | None = None
    region: str | None = None
    fingerprint: str | None = None

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# --- Endpoints ---
@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    try:
        file_path = os.path.join(os.path.dirname(__file__), "index.html")
        with open(file_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except Exception as e:
        return HTMLResponse(content=f"<h1>Server Error</h1><p>Details: {str(e)}</p>", status_code=500)

@app.get("/parts", response_model=list[PartOut])
def list_parts():
    conn = get_db()
    rows = conn.execute("SELECT id, part_number_current, part_name, category, region, fingerprint FROM parts").fetchall()
    conn.close()
    return [dict(r) for r in rows]

@app.get("/parts/{part_number}", response_model=PartOut)
def get_part(part_number: str):
    conn = get_db()
    row = conn.execute("SELECT id, part_number_current, part_name, category, region, fingerprint FROM parts WHERE part_number_current = ?", (part_number,)).fetchone()
    conn.close()
    if row is None:
        raise HTTPException(status_code=404, detail="Part not found")
    return dict(row)

@app.post("/register")
async def register_part(
    part_number: str = Form(...),
    part_name: str = Form(...),
    category: str = Form(None),
    region: str = Form(None),
    file: UploadFile = File(...)
):
    try:
        contents = await file.read()
        embedding = get_embedding(contents)
        fingerprint_json = json.dumps(embedding)

        conn = get_db()
        try:
            conn.execute(
                """
                INSERT INTO parts (part_number_current, part_name, category, region, fingerprint) 
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(part_number_current) DO UPDATE SET 
                    fingerprint=excluded.fingerprint,
                    part_name=excluded.part_name,
                    category=excluded.category,
                    region=excluded.region
                """,
                (part_number, part_name, category, region, fingerprint_json)
            )
            conn.commit()
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            conn.close()
            
        return {"status": "success", "message": "Part registered/updated successfully!"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/extract-text")
async def extract_text(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        extracted_text = pytesseract.image_to_string(image, lang='eng')
        clean_text = " ".join(extracted_text.split())
        return {"extracted_text": clean_text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR Error: {str(e)}")

@app.post("/verify/{part_number}")
async def verify_part(part_number: str, file: UploadFile = File(...)):
    try:
        contents = await file.read()
        new_embedding = get_embedding(contents)

        conn = get_db()
        row = conn.execute("SELECT fingerprint, part_name FROM parts WHERE part_number_current = ?", (part_number,)).fetchone()
        conn.close()

        if not row:
            raise HTTPException(status_code=404, detail="Part not found in registry")
        
        original_fingerprint_json = row["fingerprint"]
        if not original_fingerprint_json:
            raise HTTPException(status_code=400, detail="No reference image registered for this part")

        original_embedding = json.loads(original_fingerprint_json)
        similarity = cosine_similarity(new_embedding, original_embedding)
        
        is_authentic = similarity >= 0.80 

        return {
            "part_number": part_number,
            "part_name": row["part_name"],
            "status": "Authentic ✅" if is_authentic else "Suspicious / Counterfeit ❌",
            "similarity_score": f"{round(similarity * 100, 2)}%"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error: {str(e)}")

# 🔥 Endpoint جدید: تشخیص و بررسی خودکار با یک کلیک 🔥
@app.post("/auto-verify")
async def auto_verify(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        
        # 1. خواندن متن با OCR
        image = Image.open(io.BytesIO(contents))
        extracted_text = pytesseract.image_to_string(image, lang='eng')
        
        # 2. پیدا کردن شماره قطعه با Regex
        match = re.search(r'[A-Z0-9-]{5,}', extracted_text.upper())
        if not match:
            raise HTTPException(status_code=400, detail="Could not detect a valid part number in the image.")
        
        part_number = match.group(0)
        
        # 3. بررسی اصالت با AI (DINOv2)
        new_embedding = get_embedding(contents)
        
        conn = get_db()
        row = conn.execute("SELECT fingerprint, part_name FROM parts WHERE part_number_current = ?", (part_number,)).fetchone()
        conn.close()

        if not row:
            return {"status": "not_found", "part_number": part_number, "message": "Part number detected but not found in database."}
        
        if not row["fingerprint"]:
            return {"status": "no_image", "part_number": part_number, "message": "Part found but has no reference image."}

        original_embedding = json.loads(row["fingerprint"])
        similarity = cosine_similarity(new_embedding, original_embedding)
        is_authentic = similarity >= 0.80 

        return {
            "part_number": part_number,
            "part_name": row["part_name"],
            "status": "Authentic ✅" if is_authentic else "Suspicious / Counterfeit ❌",
            "similarity_score": f"{round(similarity * 100, 2)}%"
        }
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Auto-Verify Error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=3000)