from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
import shutil
import os
from processing import VideoProcessor
import uuid
import torch

app = FastAPI()

# In-memory dictionary to store results
results_db = {}

@app.get("/")
async def main():
    content = """
<body>
<form action="/label-video/" enctype="multipart/form-data" method="post">
<input name="video" type="file" accept="video/*">
<input type="submit">
</form>
</body>
    """
    return HTMLResponse(content=content)

@app.post("/label-video/")
async def label_video(video: UploadFile = File(...)):
    # Create a unique filename to avoid conflicts
    temp_video_path = f"{uuid.uuid4()}-{video.filename}"
    
    try:
        # Save the uploaded video file
        with open(temp_video_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)

        # Initialize the video processor
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        processor = VideoProcessor(
            use_demo_mode=True,
            use_object_detection=True,
            device=device
        )

        # Process the video
        results = processor.process_video(temp_video_path)
        
        # Generate a unique ID for this result
        result_id = str(uuid.uuid4())
        results_db[result_id] = results
        
        return {"result_id": result_id, "filename": video.filename}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up the temporary video file
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)

@app.get("/results/{result_id}")
async def get_results(result_id: str):
    if result_id not in results_db:
        raise HTTPException(status_code=404, detail="Result not found")
    return results_db[result_id]
