from pydantic import BaseModel, Field

class HouseFeatures(BaseModel):
    area: float
    bhk: int
    bathrooms: int

    location: str = Field(..., description="Must be a known city")