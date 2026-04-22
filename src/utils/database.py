# ============================================================================
# URRIS v3.5 — Database Connection
# SQLAlchemy engine & session factory
# ============================================================================

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from src.utils.config import get_settings


settings = get_settings()

# ── Engine (connection pool) ───────────────────────────────────────────────
engine = create_engine(
    settings.database_url,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,  # verify connections before use
    echo=settings.environment == "development",
)

# ── Session Factory ────────────────────────────────────────────────────────
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


# ── Declarative Base ───────────────────────────────────────────────────────
class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""
    pass


# ── Dependency (FastAPI) ──────────────────────────────────────────────────
def get_db():
    """Yield a database session for FastAPI dependency injection."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
