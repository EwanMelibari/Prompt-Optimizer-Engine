from fastapi import FastAPI

app = FastAPI(
    title="Prompt Optimizer Engine",
    description="An adaptive, real-time prompt enhancement engine designed to help users construct clearer, more effective AI prompts.",
    version="0.1.0",
)

@app.get("/")
def root():
    return {"message": "Welcome to the Prompt Optimizer Engine!"}