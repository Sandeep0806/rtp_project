from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import shutil
import os
from processing import VideoProcessor
import uuid
import asyncio
import torch

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# In-memory dictionary to store results
results_db = {}
# In-memory dictionary to store processing status
status_db = {}

@app.get("/", response_class=HTMLResponse)
async def main(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

async def process_video_task(video_path: str, result_id: str):
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        processor = VideoProcessor(
            use_demo_mode=True,
            use_object_detection=True,
            device=device
        )
        results = processor.process_video(video_path)
        results_db[result_id] = results
        status_db[result_id] = "completed"
    except Exception as e:
        status_db[result_id] = "failed"
        results_db[result_id] = {"error": str(e)}
    finally:
        if os.path.exists(video_path):
            os.remove(video_path)

@app.post("/label-video/")
async def label_video(video: UploadFile = File(...)):
    temp_video_path = f"{uuid.uuid4()}-{video.filename}"
    
    with open(temp_video_path, "wb") as buffer:
        shutil.copyfileobj(video.file, buffer)

    result_id = str(uuid.uuid4())
    results_db[result_id] = None
    status_db[result_id] = "processing"

    # Run the processing in the background
    asyncio.create_task(process_video_task(temp_video_path, result_id))
    
    return JSONResponse(content={"result_id": result_id})


@app.get("/results/{result_id}")
async def get_results(result_id: str):
    if result_id not in status_db:
        raise HTTPException(status_code=404, detail="Result not found")

    status = status_db.get(result_id)
    results = results_db.get(result_id)

    return {"status": status, "results": results}
