"""Async access to a private, pre-provisioned S3-compatible bucket."""

from collections.abc import AsyncIterator, Iterator
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from typing import BinaryIO
from urllib.parse import quote

import aioboto3
from aiobotocore.client import AioBaseClient
from aiobotocore.response import StreamingBody
from aiohttp import ClientError as HTTPClientError
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ObjectStoreError(RuntimeError):
    """A storage operation failed without exposing credentials or signed request URLs."""


class S3Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="S3_",
        env_file=".env",
        env_file_encoding="utf-8-sig",
        extra="ignore",
        hide_input_in_errors=True,
        env_ignore_empty=True,
    )
    endpoint_url: str | None = None
    access_key: SecretStr | None = None
    secret_key: SecretStr | None = None
    bucket_name: str | None = None
    region: str | None = None
    download_via_app: bool = False

    @property
    def enabled(self) -> bool:
        if not self.bucket_name and any(
            (self.endpoint_url, self.access_key, self.secret_key, self.region)
        ):
            raise ObjectStoreError("Для файлового архива укажите S3_BUCKET_NAME.")
        if bool(self.access_key) != bool(self.secret_key):
            raise ObjectStoreError("Укажите S3_ACCESS_KEY и S3_SECRET_KEY вместе.")
        return bool(self.bucket_name)


@contextmanager
def _storage_errors() -> Iterator[None]:
    try:
        yield
    except ClientError as error:
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if status == 403:
            raise ObjectStoreError("S3 отказал в доступе к файлу.") from error
        if status == 404:
            raise ObjectStoreError("Бакет или файл не найден в S3.") from error
        raise ObjectStoreError("S3 не выполнил запрос.") from error
    except (BotoCoreError, HTTPClientError, OSError) as error:
        raise ObjectStoreError(
            "Не удалось выполнить запрос к S3. Проверьте подключение и настройки."
        ) from error


class S3ObjectStore:
    def __init__(self, client: AioBaseClient, bucket: str) -> None:
        self.client = client
        self.bucket = bucket

    async def upload(self, key: str, data: bytes | BinaryIO) -> None:
        with _storage_errors():
            await self.client.put_object(Bucket=self.bucket, Key=key, Body=data)

    @asynccontextmanager
    async def open_stream(self, key: str) -> AsyncIterator[StreamingBody]:
        with _storage_errors():
            response = await self.client.get_object(Bucket=self.bucket, Key=key)
            body = response["Body"]
            try:
                yield body
            finally:
                body.close()

    async def delete(self, key: str) -> None:
        with _storage_errors():
            await self.client.delete_object(Bucket=self.bucket, Key=key)

    async def download_url(
        self, key: str, filename: str, *, expires_in: int = 300
    ) -> str:
        if not 1 <= expires_in <= 604800:
            raise ValueError("Срок действия ссылки должен быть от 1 секунды до 7 дней.")
        params = {
            "Bucket": self.bucket,
            "Key": key,
            "ResponseContentType": "application/octet-stream",
            "ResponseContentDisposition": "attachment; filename*=UTF-8''"
            + quote(filename, safe=""),
        }
        with _storage_errors():
            return await self.client.generate_presigned_url(
                "get_object", Params=params, ExpiresIn=expires_in
            )


@asynccontextmanager
async def open_object_store(settings: S3Settings) -> AsyncIterator[S3ObjectStore]:
    if not settings.enabled or not settings.bucket_name:
        raise ObjectStoreError("Файловый архив S3 не настроен.")
    async with AsyncExitStack() as stack:
        with _storage_errors():
            try:
                client = await stack.enter_async_context(
                    aioboto3.Session().client(
                        "s3",
                        endpoint_url=settings.endpoint_url,
                        region_name=settings.region,
                        aws_access_key_id=settings.access_key.get_secret_value()
                        if settings.access_key
                        else None,
                        aws_secret_access_key=settings.secret_key.get_secret_value()
                        if settings.secret_key
                        else None,
                        config=Config(
                            signature_version="s3v4",
                            connect_timeout=5,
                            read_timeout=30,
                            retries={"mode": "standard", "total_max_attempts": 3},
                        ),
                    )
                )
            except ValueError as error:
                raise ObjectStoreError(
                    "Проверьте адрес S3_ENDPOINT_URL и регион S3_REGION."
                ) from error
        yield S3ObjectStore(client, settings.bucket_name)
