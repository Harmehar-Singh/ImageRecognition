""
"Create the main.py file that will run the FastAPI application for image recognition. This file should import the necessary modules and start the server when executed."
""
from app import app
import uvicorn
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
    