from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware  # ADD THIS
import face_recognition
import numpy as np
import pickle
import os
from typing import List, Dict
import cv2
from pydantic import BaseModel
import base64
from io import BytesIO
from PIL import Image

app = FastAPI(title="Face Recognition API")

# ADD CORS MIDDLEWARE - CRITICAL FOR WEB INTERFACE
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Storage file for face encodings
ENCODINGS_FILE = "face_encodings.pkl"

# In-memory storage (will be persisted to file)
face_database: Dict[str, List[float]] = {}


def load_encodings():
    """Load face encodings from file"""
    global face_database
    if os.path.exists(ENCODINGS_FILE):
        with open(ENCODINGS_FILE, 'rb') as f:
            face_database = pickle.load(f)
        print(f"Loaded {len(face_database)} face encodings")
    else:
        face_database = {}


def save_encodings():
    """Save face encodings to file"""
    with open(ENCODINGS_FILE, 'wb') as f:
        pickle.dump(face_database, f)
    print(f"Saved {len(face_database)} face encodings")


def process_image(file_bytes: bytes) -> np.ndarray:
    """Convert uploaded file to numpy array"""
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    # Convert BGR to RGB (face_recognition uses RGB)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_rgb


class RegisterResponse(BaseModel):
    message: str
    person_id: str
    faces_detected: int


class IdentifyResponse(BaseModel):
    identified: bool
    person_id: str = None
    confidence: float = None
    message: str


@app.on_event("startup")
async def startup_event():
    """Load encodings on startup"""
    load_encodings()


@app.get("/")
async def root():
    return {
        "message": "Face Recognition API",
        "endpoints": {
            "/register": "POST - Register a new face",
            "/identify": "POST - Identify a face",
            "/list": "GET - List all registered persons",
            "/delete/{person_id}": "DELETE - Delete a person",
            "/health": "GET - Health check"
        }
    }


@app.post("/register", response_model=RegisterResponse)
async def register_face(
    person_id: str,
    file: UploadFile = File(...)
):
    """
    Register a new face in the system
    
    Args:
        person_id: Unique identifier for the person
        file: Image file containing the face
    
    Returns:
        Registration confirmation with person_id
    """
    try:
        # Read image file
        contents = await file.read()
        img = process_image(contents)
        
        # Detect faces
        face_locations = face_recognition.face_locations(img)
        
        if len(face_locations) == 0:
            raise HTTPException(status_code=400, detail="No face detected in image")
        
        if len(face_locations) > 1:
            raise HTTPException(
                status_code=400, 
                detail=f"Multiple faces detected ({len(face_locations)}). Please provide image with single face"
            )
        
        # Get face encodings
        face_encodings = face_recognition.face_encodings(img, face_locations)
        
        if len(face_encodings) == 0:
            raise HTTPException(status_code=400, detail="Could not encode face")
        
        # Store encoding
        face_database[person_id] = face_encodings[0].tolist()
        save_encodings()
        
        return RegisterResponse(
            message="Face registered successfully",
            person_id=person_id,
            faces_detected=len(face_locations)
        )
        
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@app.post("/identify", response_model=IdentifyResponse)
async def identify_face(
    file: UploadFile = File(...),
    tolerance: float = 0.6
):
    """
    Identify a face from the registered database
    
    Args:
        file: Image file containing the face to identify
        tolerance: Face matching tolerance (lower is more strict, default 0.6)
    
    Returns:
        Identification result with person_id if match found
    """
    try:
        if not face_database:
            raise HTTPException(status_code=400, detail="No faces registered in database")
        
        # Read image file
        contents = await file.read()
        img = process_image(contents)
        
        # Detect faces
        face_locations = face_recognition.face_locations(img)
        
        if len(face_locations) == 0:
            return IdentifyResponse(
                identified=False,
                message="No face detected in image"
            )
        
        # Get face encodings
        face_encodings = face_recognition.face_encodings(img, face_locations)
        
        if len(face_encodings) == 0:
            return IdentifyResponse(
                identified=False,
                message="Could not encode face"
            )
        
        # Compare with all registered faces
        unknown_encoding = face_encodings[0]
        
        best_match_id = None
        best_distance = float('inf')
        
        for person_id, known_encoding in face_database.items():
            # Calculate face distance
            distance = face_recognition.face_distance([known_encoding], unknown_encoding)[0]
            
            if distance < best_distance:
                best_distance = distance
                best_match_id = person_id
        
        # Check if best match is within tolerance
        if best_distance <= tolerance:
            confidence = (1 - best_distance) * 100
            return IdentifyResponse(
                identified=True,
                person_id=best_match_id,
                confidence=round(confidence, 2),
                message=f"Face identified as {best_match_id}"
            )
        else:
            return IdentifyResponse(
                identified=False,
                message="No matching face found in database"
            )
        
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@app.get("/list")
async def list_registered_faces():
    """
    List all registered person IDs
    
    Returns:
        List of all registered person IDs
    """
    return {
        "total_registered": len(face_database),
        "person_ids": list(face_database.keys())
    }


@app.delete("/delete/{person_id}")
async def delete_face(person_id: str):
    """
    Delete a registered face from the database
    
    Args:
        person_id: ID of the person to delete
    
    Returns:
        Deletion confirmation
    """
    if person_id not in face_database:
        raise HTTPException(status_code=404, detail=f"Person ID '{person_id}' not found")
    
    del face_database[person_id]
    save_encodings()
    
    return {
        "message": f"Person ID '{person_id}' deleted successfully",
        "remaining_registered": len(face_database)
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "registered_faces": len(face_database)
    }

class IdentifiedFace(BaseModel):
    person_id: str
    confidence: float


class IdentifyStreamResponse(BaseModel):
    identified_faces: List[IdentifiedFace]




@app.post("/identify-stream", response_model=IdentifyStreamResponse)
async def identify_stream(
    file: UploadFile = File(...),
    tolerance: float = 0.6,
    scale_factor: float = 1.0
):
    try:
        if not face_database:
            return {"identified_faces": []}

        contents = await file.read()
        img = process_image(contents)

        # Optional downscale for performance
        if scale_factor < 1.0:
            img = cv2.resize(
                img,
                (0, 0),
                fx=scale_factor,
                fy=scale_factor
            )

        face_locations = face_recognition.face_locations(img)

        if not face_locations:
            return {"identified_faces": []}

        face_encodings = face_recognition.face_encodings(img, face_locations)

        identified_faces = []

        for unknown_encoding in face_encodings:
            best_match_id = None
            best_distance = float("inf")

            for person_id, known_encoding in face_database.items():
                distance = face_recognition.face_distance(
                    [known_encoding],
                    unknown_encoding
                )[0]

                if distance < best_distance:
                    best_distance = distance
                    best_match_id = person_id

            if best_distance <= tolerance:
                confidence = (1 - best_distance) * 100
                identified_faces.append({
                    "person_id": best_match_id,
                    "confidence": round(confidence, 2)
                })

        return {"identified_faces": identified_faces}

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Stream identification error: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)