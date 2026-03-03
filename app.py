#D:\.a Remove BG\backend\python

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from rembg import remove
import io

# Initialize the FastAPI app
app = FastAPI(title="Background Removal API")

# Configure CORS (Cross-Origin Resource Sharing)
# This is CRITICAL. It allows your Vercel frontend domain to securely talk to your Hugging Face backend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://remove-bg-fronted.vercel.app"],  # IMPORTANT: Once Vercel is live, replace "*" with your actual Vercel URL (e.g., ["https://my-bg-remover.vercel.app"])
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "API is running. Send a POST request to /api/remove-bg-image"}

@app.post("/api/remove-bg-image")
async def remove_background_image(file: UploadFile = File(...)):
    """
    Receives an image, removes the background in-memory, and returns the PNG byte stream.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image.")
    
    try:
        # 1. Read the uploaded file directly into memory (no saving to disk)
        input_bytes = await file.read()
        
        # 2. Process the bytes using rembg
        output_bytes = remove(input_bytes)
        
        # 3. Return the processed bytes as a direct image response
        return Response(content=output_bytes, media_type="image/png")
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

