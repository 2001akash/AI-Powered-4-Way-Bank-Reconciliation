from sqlalchemy import Column, Integer, String, DateTime, JSON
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
