import asyncio
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlsplit

from aiohttp import web
from aiohttp.test_utils import TestServer
from botocore.exceptions import ClientError, EndpointConnectionError
from sqlalchemy import URL, create_engine, delete, select
from sqlalchemy.orm import Session
from streamlit.testing.v1 import AppTest

from storage.activity_models import ActivitySource, Profession, SourceUpload
from storage.database import make_engine, session_factory, write_transaction
from storage.models import Base
from storage.object_store import (
    ObjectStoreError,
    S3ObjectStore,
    S3Settings,
    open_object_store,
)
from storage.source_uploads import archive_upload, ready_uploads


class S3Tests(unittest.IsolatedAsyncioTestCase):
    async def test_sdk_round_trip_stream_delete_and_signed_download(self):
        objects = {}

        async def handle(request):
            self.assertTrue(
                request.headers.get("Authorization", "").startswith("AWS4-HMAC-SHA256 ")
            )
            key = request.match_info["key"]
            if request.method == "PUT":
                objects[key] = await request.read()
                return web.Response()
            if request.method == "DELETE":
                objects.pop(key, None)
                return web.Response(status=204)
            if key not in objects:
                return web.Response(
                    status=404, text="<Error><Code>NoSuchKey</Code></Error>"
                )
            return web.Response(body=objects[key])

        app = web.Application()
        app.router.add_route("*", "/test-bucket/{key:.*}", handle)
        async with TestServer(app) as server:
            settings = S3Settings(
                _env_file=None,
                endpoint_url=str(server.make_url("/")),
                access_key="testing",
                secret_key="testing",
                bucket_name="test-bucket",
                region="eu-central-1",
            )
            async with open_object_store(settings) as store:
                await store.upload("activity/example", b"sample")
                async with store.open_stream("activity/example") as body:
                    self.assertEqual(await body.read(2), b"sa")
                    self.assertEqual(await body.read(), b"mple")
                link = urlsplit(
                    await store.download_url("activity/example", "Файл 1.txt")
                )
                self.assertEqual(link.path, "/test-bucket/activity/example")
                query = parse_qs(link.query)
                self.assertEqual(query["X-Amz-Expires"], ["300"])
                self.assertIn("X-Amz-Signature", query)
                self.assertIn("attachment;", query["response-content-disposition"][0])
                await store.delete("activity/example")
                with self.assertRaisesRegex(ObjectStoreError, "не найден"):
                    async with store.open_stream("activity/example"):
                        self.fail("deleted object returned")

    async def test_network_failure_during_read_closes_body(self):
        body = MagicMock()
        body.read = AsyncMock(
            side_effect=EndpointConnectionError(endpoint_url="https://invalid")
        )
        client = AsyncMock()
        client.get_object.return_value = {"Body": body}
        store = S3ObjectStore(client, "test-bucket")
        with self.assertRaises(ObjectStoreError):
            async with store.open_stream("key") as stream:
                await stream.read()
        body.close.assert_called_once()

    async def test_upload_access_denied_is_safe_to_show_in_the_portal(self):
        client = AsyncMock()
        client.put_object.side_effect = ClientError(
            {
                "Error": {"Code": "AccessDenied", "Message": "private SDK details"},
                "ResponseMetadata": {"HTTPStatusCode": 403},
            },
            "PutObject",
        )
        with self.assertRaisesRegex(ObjectStoreError, "отказал в доступе") as failure:
            await S3ObjectStore(client, "test-bucket").upload("key", b"data")
        self.assertNotIn("private SDK details", str(failure.exception))

    async def test_disabled_and_incomplete_settings_never_open_a_client(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("storage.object_store.aioboto3.Session") as sdk,
        ):
            self.assertFalse(S3Settings(_env_file=None).enabled)
            for settings in (
                S3Settings(_env_file=None),
                S3Settings(_env_file=None, region="custom"),
                S3Settings(_env_file=None, bucket_name="test", secret_key="testing"),
            ):
                with self.assertRaises(ObjectStoreError):
                    async with open_object_store(settings):
                        self.fail("invalid configuration reached the network")
            sdk.assert_not_called()


class SourceArchivePortalTests(unittest.TestCase):
    def test_vacancy_upload_preserves_source_and_retries_original_through_the_form(
        self,
    ):
        data = b"employer,title,text\nExample,Developer,Write code"
        objects = AsyncMock(spec=S3ObjectStore)
        objects.upload.side_effect = [ObjectStoreError("S3 unavailable"), None]
        objects.download_url.return_value = "https://example.test/download"

        @asynccontextmanager
        async def open_store(settings):
            yield objects

        with TemporaryDirectory() as directory:
            url = URL.create("sqlite", database=str(Path(directory) / "app.sqlite"))
            engine = create_engine(url)
            try:
                Base.metadata.create_all(engine)
                with Session(engine) as db, db.begin():
                    db.add(Profession(id="profession", name="Разработчик"))
                with (
                    patch.dict(
                        "os.environ",
                        {"APP_DATABASE_URL": str(url), "S3_BUCKET_NAME": "test-bucket"},
                    ),
                    patch("apps.head_app.open_object_store", open_store),
                    patch("apps.head_app.extractor", return_value=None),
                    patch(
                        "apps.head_app.run_extraction", new_callable=AsyncMock
                    ) as extract,
                ):
                    app = AppTest.from_string(
                        """
import os
from types import SimpleNamespace
from apps.head_app import screen_sources
from storage.database import make_engine, run_async, session_factory

async def render():
    engine = make_engine(os.environ["APP_DATABASE_URL"])
    try:
        await screen_sources(SimpleNamespace(id="teacher"), session_factory(engine))
    finally:
        await engine.dispose()

run_async(render())
""",
                        default_timeout=20,
                    ).run()
                    app.file_uploader[1].upload("jobs.csv", data, "text/csv")

                    def click(label):
                        next(
                            button for button in app.button if button.label == label
                        ).click().run()
                        self.assertFalse(app.exception)

                    click("Загрузить вакансии")
                    self.assertTrue(
                        any(
                            "Оригинал пока недоступен" in msg.value
                            for msg in app.warning
                        )
                    )
                    click("Загрузить вакансии")
                    click("Подготовить ссылку")
                    self.assertEqual(
                        app.get("link_button")[0].proto.url,
                        objects.download_url.return_value,
                    )
                    body = AsyncMock()
                    body.read.return_value = data
                    objects.open_stream.return_value.__aenter__.return_value = body
                    with patch.dict("os.environ", {"S3_DOWNLOAD_VIA_APP": "true"}):
                        app.run()
                        click("Подготовить файл")
                        self.assertEqual(
                            app.get("download_button")[0].label, "Скачать оригинал"
                        )
                    body.read.assert_awaited_once()
                    objects.download_url.assert_awaited_once()
                    extract.assert_awaited_once()
                    self.assertEqual(objects.upload.await_count, 2)
                    with Session(engine) as db:
                        self.assertEqual(
                            db.scalars(select(ActivitySource)).one().content,
                            "Developer\nWrite code",
                        )
                        self.assertTrue(db.scalars(select(SourceUpload)).one().ready)
            finally:
                engine.dispose()


class SourceArchiveTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        url = URL.create(
            "sqlite+aiosqlite", database=str(Path(directory.name) / "app.sqlite")
        )
        engine = make_engine(str(url))
        self.addAsyncCleanup(engine.dispose)
        self.factory = session_factory(engine)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with self.factory.begin() as db:
            db.add_all([Profession(id=key, name=key) for key in ("first", "second")])

    async def test_failed_upload_is_hidden_and_retry_reuses_key(self):
        store = AsyncMock(spec=S3ObjectStore)
        store.upload.side_effect = [ObjectStoreError("denied"), None]
        args = (self.factory, store, "first", r"C:\docs\original.txt", b"original")
        with self.assertRaises(ObjectStoreError):
            await archive_upload(*args)
        self.assertEqual(await ready_uploads(self.factory, "first"), [])
        await archive_upload(*args)
        await archive_upload(*args)
        self.assertEqual(store.upload.await_count, 2)
        (row,) = await ready_uploads(self.factory, "first")
        self.assertEqual(row.filename, "original.txt")
        for call in store.upload.await_args_list:
            self.assertEqual(call.args, (row.object_key, b"original"))
        self.assertEqual(await ready_uploads(self.factory, "second"), [])

    async def test_duplicate_writers_converge_and_metadata_delete_rolls_back(self):
        store = AsyncMock(spec=S3ObjectStore)
        await asyncio.gather(
            *(
                archive_upload(self.factory, store, "first", "f.txt", b"x")
                for _ in range(3)
            )
        )
        (row,) = await ready_uploads(self.factory, "first")
        with self.assertRaises(ValueError):
            async with write_transaction(self.factory) as db:
                await db.execute(delete(SourceUpload))
                raise ValueError("abort")
        async with self.factory() as db:
            self.assertEqual(await db.scalar(select(SourceUpload.digest)), row.digest)
        async with write_transaction(self.factory) as db:
            await db.execute(delete(SourceUpload))
        self.assertEqual(await ready_uploads(self.factory, "first"), [])
