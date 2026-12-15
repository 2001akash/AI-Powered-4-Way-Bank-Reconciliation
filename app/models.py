from sqlalchemy import Column, ForeignKey, Integer, String, DateTime, JSON
from sqlalchemy.orm import DeclarativeBase
from datetime import datetime, timezone

class Base(DeclarativeBase):
    pass

class Run(Base):
    __tablename__ = "runs"
    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    config = Column(JSON, default=dict)
    summary = Column(JSON, default=dict)

class Result(Base):
    __tablename__ = "results"
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, index=True)
    urn = Column(String(64), index=True)
    status = Column(String(32), index=True)
    reasons = Column(JSON, default=list)
    sources = Column(JSON, default=dict)
    variance = Column(JSON, default=dict)

class Investigation(Base):
    __tablename__ = "investigations"
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, index=True)
    cluster_key = Column(String(255), index=True)
    finding = Column(JSON, default=dict)


class InvestigationReviewState(Base):
    __tablename__ = "investigation_review_states"
    id = Column(Integer, primary_key=True)
    investigation_id = Column(ForeignKey("investigations.id"), unique=True, index=True)
    status = Column(String(32), default="pending_review", nullable=False)
    assigned_to = Column(String(100), nullable=True)
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class ReviewAuditEvent(Base):
    __tablename__ = "review_audit_events"
    id = Column(Integer, primary_key=True)
    investigation_id = Column(ForeignKey("investigations.id"), index=True)
    action = Column(String(16), nullable=False)
    actor = Column(String(100), nullable=False)
    assignee = Column(String(100), nullable=True)
    reason = Column(String(1000), nullable=False)
    previous_status = Column(String(32), nullable=False)
    new_status = Column(String(32), nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
