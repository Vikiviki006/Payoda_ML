"""Runner script to launch production FastAPI server."""

import sys
import uvicorn

if __name__ == "__main__":
    print("Starting FastAPI production REST API server on http://127.0.0.1:8000 ...")
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=True)
