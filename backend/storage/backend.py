"""
storage/backend.py — Pluggable Local / S3-Compatible (Cloudflare R2, AWS S3, MinIO) Storage.

Defaults to LocalStorage under `outputs/` when `S3_BUCKET` is unset.
"""
from __future__ import annotations

import logging
import os
import shutil
from typing import Optional

import config

logger = logging.getLogger("JalStorage")


class LocalStorage:
    def __init__(self, root: Optional[str] = None) -> None:
        self.root = os.path.abspath(root or config.OUTPUT_DIR)
        os.makedirs(self.root, exist_ok=True)
        self.mode = "local"

    def _resolve(self, key: str) -> str:
        safe = key.lstrip("/").replace("..", "")
        path = os.path.abspath(os.path.join(self.root, safe))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def put_file(self, local_path: str, key: str, content_type: str = "application/octet-stream") -> str:
        dst = self._resolve(key)
        if os.path.abspath(local_path) != dst:
            shutil.copy2(local_path, dst)
        return key

    def get_download_url(self, key: str, expires_s: int = 3600) -> Optional[str]:
        return None  # Flask serves local files directly via send_file

    def exists(self, key: str) -> bool:
        return os.path.exists(self._resolve(key))


class S3Storage:
    def __init__(
        self,
        bucket: str,
        endpoint_url: Optional[str] = None,
        region: str = "auto",
        public_base_url: Optional[str] = None,
    ) -> None:
        import boto3

        self.bucket = bucket
        self.public_base_url = (public_base_url or "").rstrip("/")
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint_url or None,
            region_name=region,
            aws_access_key_id=os.environ.get("S3_ACCESS_KEY_ID") or os.environ.get("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.environ.get("S3_SECRET_ACCESS_KEY") or os.environ.get("AWS_SECRET_ACCESS_KEY"),
        )
        self.mode = "s3"

    def put_file(self, local_path: str, key: str, content_type: str = "application/octet-stream") -> str:
        clean_key = key.lstrip("/")
        self.client.upload_file(
            local_path,
            self.bucket,
            clean_key,
            ExtraArgs={"ContentType": content_type},
        )
        return clean_key

    def get_download_url(self, key: str, expires_s: int = 3600) -> Optional[str]:
        clean_key = key.lstrip("/")
        if self.public_base_url:
            return f"{self.public_base_url}/{clean_key}"
        return self.client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": clean_key},
            ExpiresIn=expires_s,
        )

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key.lstrip("/"))
            return True
        except Exception:
            return False


_STORAGE_SINGLETON = None


def get_storage():
    global _STORAGE_SINGLETON
    if _STORAGE_SINGLETON is not None:
        return _STORAGE_SINGLETON

    bucket = os.environ.get("S3_BUCKET", "").strip()
    if bucket:
        try:
            _STORAGE_SINGLETON = S3Storage(
                bucket=bucket,
                endpoint_url=os.environ.get("S3_ENDPOINT_URL", "").strip() or None,
                region=os.environ.get("S3_REGION", "auto").strip() or "auto",
                public_base_url=os.environ.get("S3_PUBLIC_URL", "").strip() or None,
            )
            logger.info("Initialized S3/R2 storage backend (bucket=%s)", bucket)
            return _STORAGE_SINGLETON
        except Exception as exc:
            logger.warning("S3Storage unavailable (%s); falling back to LocalStorage.", exc)

    _STORAGE_SINGLETON = LocalStorage()
    return _STORAGE_SINGLETON
