from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes import upload, forecast, metrics, simulate

app = FastAPI(
    title="RestaurantDemandAI API",
    description="Restaurant Food Demand Forecasting System using Prophet & ML",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "https://your-domain.com",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "RestaurantDemandAI API is running 🍽️"}

app.include_router(upload.router)
app.include_router(forecast.router)
app.include_router(metrics.router)
app.include_router(simulate.router)
