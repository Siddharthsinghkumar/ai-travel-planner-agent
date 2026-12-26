"""Authenticated pilot-member preferences and compact saved itineraries.

These routes deliberately use the strict bearer principal dependency.  They
store only the small, user-curated shape needed by the member UI; provider
tokens, links, and raw search responses never cross this persistence boundary.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy.exc import IntegrityError

from agents.database import MemberItinerary, MemberPreference, SessionLocal
from core.auth import AuthenticatedPrincipal, get_current_principal


_TRAVEL_STYLES = {"Minimalist Brutalism", "Alpine Sanctuary", "Desert Isolation"}
_SEGMENT_FIELDS = {
    "date", "flight_no", "airline", "departure_time", "arrival_time", "origin",
    "destination", "cabin", "duration", "price_inr", "currency", "stops", "note",
}
_FORBIDDEN_KEY_PARTS = (
    "token", "url", "link", "raw", "response", "secret", "credential", "password",
    "passport", "payment", "authorization", "bearer",
)
_URL_RE = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)


def _clean_optional_text(value: Optional[str], *, max_length: int, field_name: str) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if len(cleaned) > max_length:
        raise ValueError(f"{field_name} must be at most {max_length} characters")
    if _URL_RE.search(cleaned):
        raise ValueError(f"{field_name} must not contain links")
    return cleaned


class PreferencesResponse(BaseModel):
    principal_id: str
    display_name: Optional[str] = None
    travel_style: Optional[str] = None
    updated_at: Optional[datetime] = None


class PreferencesUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: Optional[str] = Field(default=None, max_length=120)
    travel_style: Optional[str] = Field(default=None, max_length=80)

    @field_validator("display_name", "travel_style")
    @classmethod
    def clean_values(cls, value: Optional[str], info):
        return _clean_optional_text(value, max_length=info.field_name == "display_name" and 120 or 80, field_name=info.field_name)

    @field_validator("travel_style")
    @classmethod
    def validate_style(cls, value: Optional[str]):
        if value is not None and value not in _TRAVEL_STYLES:
            raise ValueError("travel_style must be one of the available profile styles")
        return value


class ItinerarySegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: Optional[str] = Field(default=None, max_length=32)
    flight_no: Optional[str] = Field(default=None, max_length=32)
    airline: Optional[str] = Field(default=None, max_length=80)
    departure_time: Optional[str] = Field(default=None, max_length=32)
    arrival_time: Optional[str] = Field(default=None, max_length=32)
    origin: Optional[str] = Field(default=None, max_length=16)
    destination: Optional[str] = Field(default=None, max_length=16)
    cabin: Optional[str] = Field(default=None, max_length=40)
    duration: Optional[str] = Field(default=None, max_length=32)
    price_inr: Optional[float] = Field(default=None, ge=0, le=100_000_000)
    currency: Optional[str] = Field(default=None, max_length=8)
    stops: Optional[int] = Field(default=None, ge=0, le=20)
    note: Optional[str] = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def reject_links(self):
        for key, value in self.model_dump(exclude_none=True).items():
            if isinstance(value, str) and _URL_RE.search(value):
                raise ValueError(f"segments.{key} must not contain links")
        return self


class ItineraryCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=160)
    origin: Optional[str] = Field(default=None, max_length=64)
    destination: Optional[str] = Field(default=None, max_length=64)
    start_date: Optional[str] = Field(default=None, max_length=32)
    end_date: Optional[str] = Field(default=None, max_length=32)
    notes: Optional[str] = Field(default=None, max_length=2000)
    segments: list[ItinerarySegment] = Field(default_factory=list, max_length=12)

    @field_validator("title", "origin", "destination", "start_date", "end_date", "notes")
    @classmethod
    def clean_text(cls, value: Optional[str], info):
        max_length = {
            "title": 160,
            "origin": 64,
            "destination": 64,
            "start_date": 32,
            "end_date": 32,
            "notes": 2000,
        }[info.field_name]
        return _clean_optional_text(value, max_length=max_length, field_name=info.field_name) or ("" if info.field_name == "title" else None)

    @model_validator(mode="after")
    def validate_dates_and_material(self):
        payload = self.model_dump(exclude_none=True)
        if _contains_forbidden_material(payload):
            raise ValueError("itinerary contains a token, link, or raw provider response")
        if self.end_date and self.start_date and self.end_date < self.start_date:
            raise ValueError("end_date must not be before start_date")
        return self


class ItineraryResponse(BaseModel):
    id: int
    principal_id: str
    title: str
    origin: Optional[str] = None
    destination: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    notes: Optional[str] = None
    segments: list[dict[str, Any]]
    created_at: datetime
    updated_at: datetime


def _contains_forbidden_material(value: Any, *, key: str = "") -> bool:
    normalized_key = re.sub(r"[^a-z0-9]", "", key.lower())
    if any(part in normalized_key for part in _FORBIDDEN_KEY_PARTS):
        return True
    if isinstance(value, dict):
        return any(_contains_forbidden_material(child, key=str(child_key)) for child_key, child in value.items())
    if isinstance(value, (list, tuple)):
        return any(_contains_forbidden_material(child) for child in value)
    return isinstance(value, str) and bool(_URL_RE.search(value))


def _preference_response(principal_id: str, row: Optional[MemberPreference]) -> PreferencesResponse:
    return PreferencesResponse(
        principal_id=principal_id,
        display_name=row.display_name if row else None,
        travel_style=row.travel_style if row else None,
        updated_at=row.updated_at if row else None,
    )


def _itinerary_response(row: MemberItinerary) -> ItineraryResponse:
    return ItineraryResponse(
        id=row.id,
        principal_id=row.principal_id,
        title=row.title,
        origin=row.origin,
        destination=row.destination,
        start_date=row.start_date,
        end_date=row.end_date,
        notes=row.notes,
        segments=list(row.segments or []),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def build_member_router() -> APIRouter:
    router = APIRouter(tags=["member"])

    @router.get("/me/preferences", response_model=PreferencesResponse)
    def get_preferences(principal: AuthenticatedPrincipal = Depends(get_current_principal)):
        db = SessionLocal()
        try:
            row = db.query(MemberPreference).filter(MemberPreference.principal_id == principal.principal_id).first()
            return _preference_response(principal.principal_id, row)
        finally:
            db.close()

    @router.put("/me/preferences", response_model=PreferencesResponse)
    def update_preferences(
        payload: PreferencesUpdate,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ):
        db = SessionLocal()
        try:
            row = db.query(MemberPreference).filter(MemberPreference.principal_id == principal.principal_id).first()
            if row is None:
                row = MemberPreference(principal_id=principal.principal_id)
                db.add(row)
            fields = payload.model_fields_set
            if "display_name" in fields:
                row.display_name = payload.display_name
            if "travel_style" in fields:
                row.travel_style = payload.travel_style
            db.commit()
            db.refresh(row)
            return _preference_response(principal.principal_id, row)
        finally:
            db.close()

    @router.post("/me/itineraries", response_model=ItineraryResponse, status_code=status.HTTP_201_CREATED)
    def create_itinerary(
        payload: ItineraryCreate,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ):
        content = payload.model_dump(mode="json", exclude_none=True)
        fingerprint = hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        db = SessionLocal()
        try:
            existing = (
                db.query(MemberItinerary)
                .filter(
                    MemberItinerary.principal_id == principal.principal_id,
                    MemberItinerary.content_fingerprint == fingerprint,
                )
                .first()
            )
            if existing:
                return _itinerary_response(existing)
            row = MemberItinerary(
                principal_id=principal.principal_id,
                title=payload.title,
                origin=payload.origin,
                destination=payload.destination,
                start_date=payload.start_date,
                end_date=payload.end_date,
                notes=payload.notes,
                segments=[segment.model_dump(exclude_none=True) for segment in payload.segments],
                content_fingerprint=fingerprint,
            )
            db.add(row)
            try:
                db.commit()
            except IntegrityError:
                db.rollback()
                row = (
                    db.query(MemberItinerary)
                    .filter(
                        MemberItinerary.principal_id == principal.principal_id,
                        MemberItinerary.content_fingerprint == fingerprint,
                    )
                    .first()
                )
                if row is None:
                    raise
            else:
                db.refresh(row)
            return _itinerary_response(row)
        finally:
            db.close()

    @router.get("/me/itineraries", response_model=list[ItineraryResponse])
    def list_itineraries(
        limit: int = Query(default=50, ge=1, le=100),
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ):
        db = SessionLocal()
        try:
            rows = (
                db.query(MemberItinerary)
                .filter(MemberItinerary.principal_id == principal.principal_id)
                .order_by(MemberItinerary.created_at.desc(), MemberItinerary.id.desc())
                .limit(limit)
                .all()
            )
            return [_itinerary_response(row) for row in rows]
        finally:
            db.close()

    @router.delete("/me/itineraries/{itinerary_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_itinerary(itinerary_id: int, principal: AuthenticatedPrincipal = Depends(get_current_principal)):
        db = SessionLocal()
        try:
            row = (
                db.query(MemberItinerary)
                .filter(
                    MemberItinerary.id == itinerary_id,
                    MemberItinerary.principal_id == principal.principal_id,
                )
                .first()
            )
            if row is not None:
                db.delete(row)
                db.commit()
            return None
        finally:
            db.close()

    return router
