"""Create the Postgres database named in DATABASE_URL if it does not exist.

Run from backend/:  conda run -n envPyTorch python -m scripts.init_db
"""

import asyncio

import asyncpg
from sqlalchemy.engine import make_url

from app.config import settings


async def main() -> None:
    url = make_url(settings.database_url)
    conn = await asyncpg.connect(
        user=url.username, password=url.password, host=url.host, port=url.port or 5432, database="postgres"
    )
    try:
        exists = await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", url.database)
        if exists:
            print(f"database '{url.database}' already exists")
        else:
            await conn.execute(f'CREATE DATABASE "{url.database}"')
            print(f"created database '{url.database}'")
    finally:
        await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
