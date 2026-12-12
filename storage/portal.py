from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from auth.session import aware
from auth.user_repository import CurrentUser
from domain.source_weights import SourceWeights, course_source_weights
from storage.activity_models import ProgramDiscipline
from storage.database import write_transaction
from storage.models import (
    Course,
    CourseVersion,
    ExpertInvitation,
    Interview,
    Notification,
    ProfessionBoundary,
    WorkflowCommand,
    now,
)


def require_teacher(actor: CurrentUser) -> None:
    if actor.role not in {"teacher", "admin"}:
        raise PermissionError("Требуется роль методиста.")


async def create_course(
    factory: async_sessionmaker[AsyncSession],
    actor: CurrentUser,
    course_id: str,
    meta: dict,
    subjects: list[str],
) -> None:
    require_teacher(actor)
    if not meta.get("title", "").strip():
        raise ValueError("Введите название курса.")
    async with write_transaction(factory) as db:
        existing = await db.get(Course, course_id)
        if existing:
            if (
                existing.status == "cancelled"
                or existing.owner_user_id != actor.id
                or existing.course_meta != dict(meta, manual_subjects=subjects)
            ):
                raise ValueError("Заявка уже сохранена с другими параметрами.")
            return
        course = Course(
            id=course_id,
            thread_id=course_id,
            owner_user_id=actor.id,
            course_meta=dict(meta, manual_subjects=subjects),
            status="queued",
        )
        db.add(course)
        await db.flush()
        db.add(
            WorkflowCommand(
                id=f"create:{course_id}", course_id=course_id, kind="create", payload={}
            )
        )


async def delete_course(
    factory: async_sessionmaker[AsyncSession], course_id: str, actor: CurrentUser
) -> None:
    """Мягкое удаление курса владельцем. Источники и история команд остаются в архиве курса."""
    if actor.role != "teacher":
        raise PermissionError("Удалить курс может только методист-владелец.")
    async with write_transaction(factory) as db:
        owned = select(Course).where(
            Course.id == course_id, Course.owner_user_id == actor.id
        )
        if not await db.scalar(owned.with_only_columns(Course.id)):
            raise PermissionError("Курс недоступен.")
        # Тот же порядок блокировок, что у ответа эксперта и завершения интервью.
        interview_ids = (
            await db.scalars(
                select(Interview.id)
                .where(Interview.course_id == course_id)
                .order_by(Interview.id)
                .with_for_update()
            )
        ).all()
        course = await db.scalar(owned.with_for_update())
        if course is None:
            raise PermissionError("Курс недоступен.")
        if course.status == "cancelled":
            return
        pending = await db.scalar(
            select(WorkflowCommand.id)
            .where(
                WorkflowCommand.course_id == course_id,
                WorkflowCommand.status == "pending",
            )
            .limit(1)
        )
        if pending is not None:
            raise ValueError(
                "Дождитесь завершения обработки курса и повторите удаление."
            )
        await db.execute(
            update(CourseVersion)
            .where(CourseVersion.course_id == course_id)
            .values(status="archived")
        )
        await db.execute(
            delete(Notification).where(Notification.course_id == course_id)
        )
        await db.execute(
            update(Interview)
            .where(Interview.id.in_(interview_ids), Interview.status == "invited")
            .values(status="closed")
        )
        await db.execute(
            update(ExpertInvitation)
            .where(
                ExpertInvitation.interview_id.in_(interview_ids),
                ExpertInvitation.status == "active",
            )
            .values(status="revoked")
        )
        await db.execute(
            update(ProfessionBoundary)
            .where(ProfessionBoundary.course_id == course_id)
            .values(invite_token_hash=None, invite_expires_at=None)
        )
        await db.execute(
            update(ProgramDiscipline)
            .where(ProgramDiscipline.course_id == course_id)
            .values(course_id=None)
        )
        course.status = "cancelled"
        course.active_version_id = course.draft_version_id = course.next_audit_at = None


async def save_market(
    factory: async_sessionmaker[AsyncSession],
    actor: CurrentUser,
    course_id: str,
    *,
    dataset: dict | None = ...,
    overrides: dict[str, list[str]] | None = ...,
) -> None:
    """Сохранить загруженные рыночные данные и/или ручные правки соответствия навыков дисциплинам."""
    require_teacher(actor)
    async with write_transaction(factory) as db:
        course = await db.scalar(
            select(Course)
            .where(
                Course.id == course_id,
                Course.owner_user_id == actor.id,
                Course.status != "cancelled",
            )
            .with_for_update()
        )
        if course is None:
            raise PermissionError("Курс недоступен.")
        market = dict((course.course_meta or {}).get("market") or {})
        if dataset is not ...:
            if dataset is None:
                market.pop("dataset", None)
            else:
                market["dataset"] = dataset
        if overrides is not ...:
            market["overrides"] = {
                key: list(value) for key, value in (overrides or {}).items()
            }
        course.course_meta = {**course.course_meta, "market": market}


async def decide(
    factory: async_sessionmaker[AsyncSession],
    actor: CurrentUser,
    course_id: str,
    version_id: str,
    action: str,
    content: str = "",
    attachments: tuple | list = (),
) -> None:
    require_teacher(actor)
    if action not in {"approve", "reject", "revise", "refresh_materials"} or (
        action == "revise" and not (content.strip() or attachments)
    ):
        raise ValueError("Укажите решение или правку.")
    async with write_transaction(factory) as db:
        course = await db.scalar(
            select(Course)
            .where(Course.id == course_id, Course.owner_user_id == actor.id)
            .with_for_update()
        )
        if course is None:
            raise PermissionError("Курс недоступен.")
        payload = {
            "action": action,
            "actor_user_id": actor.id,
            "version_id": version_id,
            "content": content.strip()
            or ("См. приложенные материалы." if attachments else ""),
            "attachments": list(attachments),
        }
        key = f"review:{version_id}"
        existing = await db.get(WorkflowCommand, key)
        if existing and all(
            existing.payload.get(key) == value for key, value in payload.items()
        ):
            # Команды, созданные до отключения нагрузки, могут содержать дополнительные поля.
            return
        if (
            existing
            or course.draft_version_id != version_id
            or course.status not in {"waiting_for_review", "pending_update_review"}
        ):
            raise ValueError("Версия уже изменилась. Обновите страницу.")
        if action == "reject" and not course.active_version_id:
            raise ValueError("Отклонить можно обновление утверждённого курса.")
        db.add(
            WorkflowCommand(id=key, course_id=course_id, kind="review", payload=payload)
        )
        course.status = "review_queued"


WEIGHT_REVIEW_STATUSES = {"waiting_for_review", "pending_update_review"}
WEIGHT_EDITABLE_STATUSES = WEIGHT_REVIEW_STATUSES | {"waiting_for_expert", "approved"}


async def save_source_weights(
    factory: async_sessionmaker[AsyncSession],
    actor: CurrentUser,
    course_id: str,
    weights: SourceWeights,
    *,
    previous: SourceWeights,
    invitation_id: str | None = None,
) -> bool:
    """Save priorities and queue a new version when the methodologist edits a draft."""
    async with write_transaction(factory) as db:
        if actor.role == "expert":
            invitation, interview, _ = (
                await db.execute(
                    assigned_interviews(actor)
                    .where(ExpertInvitation.id == invitation_id, Course.id == course_id)
                    .with_for_update(of=Interview)
                    .execution_options(populate_existing=True)
                )
            ).first() or (None, None, None)
            if (
                invitation is None
                or invitation.status != "active"
                or aware(invitation.expires_at) <= now()
                or interview.status != "invited"
            ):
                raise PermissionError(
                    "Настройка доступна по действующему приглашению на интервью."
                )
        else:
            require_teacher(actor)
        course = await db.scalar(
            select(Course)
            .where(Course.id == course_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if course is None or (
            actor.role != "expert" and course.owner_user_id != actor.id
        ):
            raise PermissionError("Курс недоступен.")
        allowed = (
            {"waiting_for_expert"}
            if actor.role == "expert"
            else WEIGHT_EDITABLE_STATUSES
        )
        if course.status not in allowed:
            raise ValueError("Дождитесь окончания текущего шага и обновите страницу.")
        saved = course_source_weights(course.course_meta)
        if saved == weights:
            return False
        if saved != previous:
            raise ValueError(
                "Веса уже изменились. Обновите страницу перед сохранением."
            )
        recalculate = course.status in WEIGHT_REVIEW_STATUSES
        if recalculate:
            version_id = course.draft_version_id
            key = f"review:{version_id}"
            if not version_id or await db.get(WorkflowCommand, key) is not None:
                raise ValueError("Версия уже изменилась. Обновите страницу.")
            db.add(
                WorkflowCommand(
                    id=key,
                    course_id=course.id,
                    kind="review",
                    payload={
                        "action": "reweight",
                        "actor_user_id": actor.id,
                        "version_id": version_id,
                        "source_weights": weights.model_dump(),
                    },
                )
            )
            course.status = "review_queued"
        course.course_meta = {
            **course.course_meta,
            "source_weights": weights.model_dump(),
        }
        return recalculate


async def finish_without_answer(
    factory: async_sessionmaker[AsyncSession],
    actor: CurrentUser,
    course_id: str,
    interview_id: str,
    *,
    acknowledged_claim_ids: list[str] | None = None,
    manual_tasks: list[str] | None = None,
) -> None:
    require_teacher(actor)
    tasks = list(
        dict.fromkeys(line.strip() for line in manual_tasks or [] if line.strip())
    )
    if len(tasks) > 20 or any(len(task) > 2000 for task in tasks):
        raise ValueError("Укажите до 20 рабочих задач, до 2000 символов каждая.")
    async with write_transaction(factory) as db:
        interview = await db.scalar(
            select(Interview)
            .where(Interview.id == interview_id, Interview.course_id == course_id)
            .with_for_update()
        )
        course = await db.scalar(
            select(Course)
            .where(Course.id == course_id, Course.owner_user_id == actor.id)
            .with_for_update()
        )
        if course is None or interview is None:
            raise PermissionError("Интервью недоступно.")
        key = f"interview:{interview.id}:{interview.interrupt_id}"
        existing = await db.get(WorkflowCommand, key)
        if existing and existing.payload.get("action") == "finish_without_answer":
            return
        if (
            existing
            or interview.status != "invited"
            or course.status != "waiting_for_expert"
        ):
            raise ValueError("Курс уже продолжил обработку. Обновите страницу.")
        claims = interview.gap_report.get("profession_profile", {}).get("claims", [])
        allowed = {
            claim["claim_id"]
            for claim in claims
            if claim["verification_status"] == "needs_review"
        }
        selected = list(dict.fromkeys(acknowledged_claim_ids or []))
        if set(selected) - allowed:
            raise ValueError("Выберите текущие утверждения, требующие проверки.")
        if (
            interview.gap_report.get("requires_manual_input")
            and not tasks
            and not selected
        ):
            raise ValueError(
                "Укажите хотя бы одну рабочую задачу для подготовки черновика."
            )
        await db.execute(
            update(ExpertInvitation)
            .where(
                ExpertInvitation.interview_id == interview_id,
                ExpertInvitation.status == "active",
            )
            .values(status="revoked")
        )
        interview.status = "closed"
        course.status = "queued"
        db.add(
            WorkflowCommand(
                id=key,
                course_id=course.id,
                kind="resume",
                payload={
                    "interrupt_id": interview.interrupt_id,
                    "actor_user_id": actor.id,
                    "action": "finish_without_answer",
                    "acknowledged_claim_ids": selected,
                    "manual_tasks": tasks,
                },
            )
        )


async def acknowledge(
    factory: async_sessionmaker[AsyncSession], actor: CurrentUser, course_id: str
) -> None:
    require_teacher(actor)
    async with write_transaction(factory) as db:
        await db.execute(
            update(Notification)
            .where(
                Notification.user_id == actor.id,
                Notification.course_id == course_id,
                Notification.read_at.is_(None),
            )
            .values(read_at=datetime.now(UTC))
        )


async def schedule_due(
    factory: async_sessionmaker[AsyncSession], at: datetime | None = None
) -> int:
    at = at or datetime.now(UTC)
    async with write_transaction(factory) as db:
        due = (
            await db.scalars(
                select(Course)
                .where(
                    Course.status == "approved",
                    Course.active_version_id.is_not(None),
                    Course.next_audit_at <= at,
                )
                .with_for_update(skip_locked=True)
            )
        ).all()
        for course in due:
            db.add(
                WorkflowCommand(
                    id=f"audit:{uuid4()}",
                    course_id=course.id,
                    kind="relevance",
                    payload={"version_id": course.active_version_id},
                )
            )
            course.status = "queued_audit"
        return len(due)


async def retry_command(
    factory: async_sessionmaker[AsyncSession], actor: CurrentUser, course_id: str
) -> None:
    require_teacher(actor)
    async with write_transaction(factory) as db:
        course = await db.scalar(
            select(Course)
            .where(Course.id == course_id, Course.owner_user_id == actor.id)
            .with_for_update()
        )
        if course is None or course.status != "failed":
            raise ValueError("Заявка недоступна для повторного запуска.")
        command = await db.scalar(
            select(WorkflowCommand)
            .where(
                WorkflowCommand.course_id == course.id,
                WorkflowCommand.status == "failed",
            )
            .order_by(WorkflowCommand.created_at.desc())
        )
        if command is None:
            raise ValueError(
                "Лимит уточнений исчерпан. Создайте заявку с уточнённой темой."
            )
        command.status = "pending"
        expert_reply = (
            command.kind == "resume"
            and command.payload.get("action") != "finish_without_answer"
        )
        course.status = "answer_queued" if expert_reply else "queued"


REBUILD_STATUSES = frozenset(
    {"approved", "waiting_for_review", "pending_update_review", "failed"}
)


async def rebuild_course(
    factory: async_sessionmaker[AsyncSession], actor: CurrentUser, course_id: str
) -> str:
    """Поставить в очередь полную пересборку курса моделью. Утверждённая версия остаётся действующей,
    новая придёт черновиком на проверку."""
    require_teacher(actor)
    async with write_transaction(factory) as db:
        course = await db.scalar(
            select(Course)
            .where(Course.id == course_id, Course.owner_user_id == actor.id)
            .with_for_update()
        )
        if course is None:
            raise PermissionError("Курс недоступен.")
        if course.status not in REBUILD_STATUSES:
            raise ValueError(
                "Курс сейчас обрабатывается. Дождитесь окончания текущего шага."
            )
        command_id = f"create:{course_id}:{uuid4()}"
        db.add(
            WorkflowCommand(
                id=command_id, course_id=course_id, kind="create", payload={}
            )
        )
        course.status = "queued"
    return command_id


def assigned_interviews(actor: CurrentUser, *, token_hash: str | None = None):
    if actor.role != "expert":
        raise PermissionError("Требуется роль эксперта.")
    stmt = (
        select(ExpertInvitation, Interview, Course)
        .join(Interview, ExpertInvitation.interview_id == Interview.id)
        .join(Course, Interview.course_id == Course.id)
        .where(
            ExpertInvitation.expert_user_id == actor.id,
            ExpertInvitation.status.in_(["used", "active"]),
            Course.status != "cancelled",
        )
    )
    if token_hash is not None:
        stmt = stmt.where(ExpertInvitation.token_hash == token_hash)
    return stmt.order_by(Interview.created_at.desc())
