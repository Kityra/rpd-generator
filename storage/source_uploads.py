from hashlib import sha256
from pathlib import PureWindowsPath

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from storage.activity_models import Profession, SourceUpload
from storage.database import write_transaction
from storage.object_store import S3ObjectStore


async def archive_upload(
    factory: async_sessionmaker[AsyncSession],
    store: S3ObjectStore,
    profession_id: str,
    filename: str,
    data: bytes,
) -> None:
    digest = sha256(data).hexdigest()
    async with write_transaction(factory) as db:
        # Serialize first registration on PostgreSQL; SQLite already holds the writer lock.
        if await db.get(Profession, profession_id, with_for_update=True) is None:
            raise ValueError("Профессия не найдена.")
        row = await db.get(SourceUpload, (profession_id, digest))
        if row is None:
            row = SourceUpload(
                profession_id=profession_id,
                digest=digest,
                filename=PureWindowsPath(filename).name[:255] or "document",
            )
            db.add(row)
        elif row.ready:
            return
        key = row.object_key

    # A retry after either an upload or SQL failure writes identical bytes to the same key.
    await store.upload(key, data)
    async with write_transaction(factory) as db:
        await db.execute(
            update(SourceUpload)
            .where(
                SourceUpload.profession_id == profession_id,
                SourceUpload.digest == digest,
            )
            .values(ready=True)
        )


async def ready_uploads(
    factory: async_sessionmaker[AsyncSession], profession_id: str
) -> list[SourceUpload]:
    async with factory() as db:
        return list(
            await db.scalars(
                select(SourceUpload)
                .where(
                    SourceUpload.profession_id == profession_id,
                    SourceUpload.ready.is_(True),
                )
                .order_by(SourceUpload.filename, SourceUpload.digest)
            )
        )
