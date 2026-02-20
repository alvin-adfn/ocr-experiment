import os
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import settings

# Ensure data directory exists for SQLite
# Resolve relative paths relative to the project root (parent of app/)
_project_root = Path(__file__).parent.parent
_raw_path = settings.database_url.replace("sqlite+aiosqlite:///", "")
if _raw_path.startswith("./") or not _raw_path.startswith("/"):
    _db_path = _project_root / _raw_path
    _db_dir = _db_path.parent
    _db_dir.mkdir(parents=True, exist_ok=True)
    _db_url = f"sqlite+aiosqlite:///{_db_path}"
else:
    os.makedirs(os.path.dirname(_raw_path) or ".", exist_ok=True)
    _db_url = settings.database_url

engine = create_async_engine(_db_url, echo=False)
async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def get_db() -> AsyncSession:
    async with async_session() as session:
        yield session
