"""SQLAlchemy mappings for the standalone, backwards-compatible SQLite snapshot."""

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from sqlalchemy import Text, create_engine
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import NullPool


class SnapshotBase(DeclarativeBase):
    pass


class VacancyCard(SnapshotBase):
    __tablename__ = "rabota_cards"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    payload: Mapped[str] = mapped_column(Text)


class SnapshotMeta(SnapshotBase):
    __tablename__ = "rabota_meta"

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    value: Mapped[str] = mapped_column(Text)


def snapshot_sessions(
    connect: Callable[[], sqlite3.Connection],
) -> sessionmaker[Session]:
    engine = create_engine("sqlite://", creator=connect, poolclass=NullPool)
    return sessionmaker(engine)


@contextmanager
def snapshot_transaction(
    factory: sessionmaker[Session], *, write: bool = True
) -> Iterator[Session]:
    try:
        with factory.begin() as session:
            # sqlite3's legacy transaction mode does not start a transaction for SELECT.
            session.connection().exec_driver_sql(
                "BEGIN IMMEDIATE" if write else "BEGIN"
            )
            yield session
    except DBAPIError as error:
        # Preserve the exceptions exposed by VacancyStore before the ORM migration.
        if isinstance(error.orig, sqlite3.Error):
            raise error.orig from None
        raise
