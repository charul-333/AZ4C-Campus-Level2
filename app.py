
from pathlib import Path
from datetime import date, timedelta

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Import your existing project functions
from reviews.classifier import classify, load_reviews, weekly_report


# Project folders
BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"


# Create FastAPI application
app = FastAPI(
    title="TiffinRocket",
    description="Customer Complaints Analysis System",
    version="1.0.0"
)


# Serve frontend CSS and other static files
app.mount(
    "/static",
    StaticFiles(directory=str(FRONTEND_DIR)),
    name="static"
)


# Request format for review classification
class ReviewRequest(BaseModel):
    review: str = Field(min_length=1)


# Open the frontend
@app.get("/")
def home():
    index_file = FRONTEND_DIR / "index.html"

    if not index_file.exists():
        raise HTTPException(
            status_code=404,
            detail="Frontend index.html was not found."
        )

    return FileResponse(index_file)


# Check backend status
@app.get("/api/health")
def health_check():
    return {
        "status": "running",
        "application": "TiffinRocket"
    }


# Classify a customer review
@app.post("/api/classify")
def classify_review(request: ReviewRequest):

    review_text = request.review.strip()

    if not review_text:
        raise HTTPException(
            status_code=400,
            detail="Please enter a customer review."
        )

    try:
        prediction = classify([review_text])[0]

        return {
            "review": review_text,
            "theme": prediction["theme"],
            "sentiment": prediction["sentiment"]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Classification failed: {str(error)}"
        )


# Get available weeks from the generated dataset
@app.get("/api/weeks")
def get_weeks():

    try:
        reviews = load_reviews()

        if not reviews:
            return {"weeks": []}

        first_date = min(
            date.fromisoformat(row["date"][:10])
            for row in reviews
        )

        last_date = max(
            date.fromisoformat(row["date"][:10])
            for row in reviews
        )

        # Find the Monday of the first week
        monday = first_date - timedelta(days=first_date.weekday())

        weeks = []

        while monday <= last_date:
            weeks.append(monday.isoformat())
            monday += timedelta(days=7)

        return {"weeks": weeks}

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found. Generate data/reviews.csv first."
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to load weeks: {str(error)}"
        )


# Generate weekly top-three complaints
@app.get("/api/weekly-report")
def get_weekly_report(week_start: str):

    try:
        # Validate the supplied date
        selected_date = date.fromisoformat(week_start)

        if selected_date.weekday() != 0:
            raise HTTPException(
                status_code=400,
                detail="Please select a Monday as the week start."
            )

        reviews = load_reviews()

        report = weekly_report(
            reviews,
            selected_date.isoformat()
        )

        return {
            "week_start": selected_date.isoformat(),
            "top_3": report
        }

    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid date. Use YYYY-MM-DD format."
        )

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found. Generate data/reviews.csv first."
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to generate weekly report: {str(error)}"
        )
