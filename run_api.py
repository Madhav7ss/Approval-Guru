"""Start the API. Do not add --reload: on Windows it breaks Playwright's browser launch."""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000)
