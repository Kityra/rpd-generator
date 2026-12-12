"""Выполнение очереди команд с восстановлением из checkpoint."""

import argparse
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

from sqlalchemy import select, text

from auth.settings import Settings
from domain.source_weights import course_source_weights
from literature_parser import enrich_course_program, yandex_llm_expander
from orchestration.checkpointer import open_checkpointer
from orchestration.clients import YandexEvidenceClient, YandexModelClient, source_record
from orchestration.graph import build_course_graph
from orchestration.rabota_business import BusinessEvidenceClient, RabotaBusiness
from orchestration.resume import resume_graph
from orchestration.vacancy_search import PublicVacancySearch
from run_rpd import yandex_settings
from storage.database import (
    DatabaseSetupError,
    ensure_schema,
    make_engine,
    run_async,
    session_factory,
    write_transaction,
)
from storage.models import Course, CourseVersion, WorkflowCommand
from storage.workflow import SqlWorkflowStore


@asynccontextmanager
async def worker_lock(engine):
    if engine.dialect.name == "postgresql":
        async with engine.begin() as connection:
            acquired = await connection.scalar(
                text("SELECT pg_try_advisory_xact_lock(625149382)")
            )
            yield acquired
        return
    path = Path(engine.url.database).resolve().with_suffix(".worker.lock")
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError):
            yield False
        else:
            yield True


async def execute(graph, factory, cmd):
    if cmd.kind in {"resume", "review"}:
        key = cmd.payload.get("interrupt_id") or cmd.payload["version_id"]
        payload = cmd.payload
        if cmd.kind == "resume":
            async with factory() as db:
                course = await db.get(Course, cmd.course_id)
                payload = {
                    **payload,
                    "source_weights": course_source_weights(
                        course.course_meta
                    ).model_dump(),
                }
        return await resume_graph(graph, cmd.course_id, key, payload)
    config = {"configurable": {"thread_id": cmd.course_id}, "recursion_limit": 100}
    snapshot = await graph.aget_state(config)
    if snapshot.values.get("run_id") == cmd.id:
        if snapshot.next and not any(task.interrupts for task in snapshot.tasks):
            return await graph.ainvoke(None, config)
        return snapshot.values
    if cmd.kind not in {"create", "relevance"}:
        raise ValueError("Неизвестная команда.")
    async with factory() as db:
        course = await db.get(Course, cmd.course_id)
        version = (
            await db.get(CourseVersion, cmd.payload["version_id"])
            if cmd.kind == "relevance"
            else None
        )
        if cmd.kind == "relevance" and (
            version is None or version.id != course.active_version_id
        ):
            raise ValueError("Версия для аудита изменилась.")
        state = {
            "request_id": course.id,
            "owner_user_id": course.owner_user_id,
            "run_id": cmd.id,
            "mode": cmd.kind,
            "course_meta": course.course_meta,
            "manual_subjects": course.course_meta.get("manual_subjects", []),
            "baseline": version.content["program"] if version else None,
            "skill_mappings": version.content.get("skill_mappings", {})
            if version
            else {},
            # Повторная проверка ищет источники и по рабочим задачам утверждённой версии.
            "known_tasks": [
                task["title"]
                for task in (version.content.get("activity") or {}).get("tasks", [])
            ]
            if version
            else [],
        }
    return await graph.ainvoke(state, config)


async def process_next(engine, factory, graph):
    async with worker_lock(engine) as acquired:
        if not acquired:
            return False
        async with factory() as db:
            cmd = await db.scalar(
                select(WorkflowCommand)
                .where(WorkflowCommand.status == "pending")
                .order_by(WorkflowCommand.created_at, WorkflowCommand.id)
                .limit(1)
            )
        if cmd is None:
            return False
        status = "done"
        try:
            await execute(graph, factory, cmd)
        except Exception as error:  # noqa: BLE001 - persist command failure before processing the next job
            status = "failed"
            logging.getLogger(__name__).error(
                "Команда %s: %s", cmd.id, type(error).__name__
            )
        async with write_transaction(factory) as db:
            row = await db.get(WorkflowCommand, cmd.id)
            row.status = status
            if status == "failed":
                course = await db.get(Course, cmd.course_id)
                course.status = "failed"
        return True


async def run(once):
    settings = Settings()
    config = yandex_settings()
    engine = make_engine(settings.app_database_url)
    factory = session_factory(engine)
    try:
        async with open_checkpointer(settings.checkpoint_url) as saver:
            evidence = YandexEvidenceClient(config)
            rabota = RabotaBusiness.from_environment()
            public_search = (
                PublicVacancySearch(employer_careers=settings.employer_careers_enabled)
                if settings.public_vacancies_enabled
                else None
            )
            if rabota or public_search:
                evidence = BusinessEvidenceClient(
                    evidence, rabota, source_record, public_search=public_search
                )
            university_enricher = None
            if settings.literature_parser_enabled:
                expander = (
                    yandex_llm_expander(config) if settings.literature_use_llm else None
                )
                university_enricher = partial(
                    enrich_course_program, llm_expander=expander
                )
            graph = build_course_graph(
                settings,
                YandexModelClient(config),
                evidence,
                SqlWorkflowStore(factory),
                saver,
                university_literature_enricher=university_enricher,
            )
            while True:
                worked = await process_next(engine, factory, graph)
                if once:
                    return
                if not worked:
                    await asyncio.sleep(2)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    arguments = parser.parse_args()
    try:
        ensure_schema(Settings().app_database_url)
    except DatabaseSetupError as error:
        raise SystemExit(str(error))
    run_async(run(arguments.once))
