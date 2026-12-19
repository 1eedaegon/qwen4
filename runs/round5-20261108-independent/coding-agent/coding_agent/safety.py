"""Allowlisted regular files in newly created task directories only."""
import hashlib
import os
from pathlib import Path
import stat
from urllib.parse import urlsplit

MAX_FILE_BYTES = 16_384


def endpoint(url):
    value = urlsplit(url)
    if (value.scheme != "http" or value.hostname not in ("127.0.0.1", "localhost", "::1")
            or value.username or value.password or value.query or value.fragment
            or value.path not in ("", "/", "/v1", "/v1/")):
        raise ValueError("endpoint must be a localhost HTTP origin, optionally /v1")
    if value.port is None or not 1 <= value.port <= 65535:
        raise ValueError("endpoint requires an explicit valid port")
    return f"{value.scheme}://{value.netloc}/v1/chat/completions"


class Workspace:
    def __init__(self, root, task):
        self.root = Path(root)
        self.root.mkdir(mode=0o755, parents=False, exist_ok=False)
        self.editable = frozenset(task["editable"])
        self.readable = self.editable | {"public_tests.py"}
        files = {**task["files"], "public_tests.py": task["public_tests"]}
        for name, text in files.items():
            with (self.root / name).open("x", encoding="utf-8") as target:
                target.write(text)
            (self.root / name).chmod(0o644)

    def _open(self, name, write=False):
        allowed = self.editable if write else self.readable
        if not isinstance(name, str) or name not in allowed or Path(name).name != name:
            raise ValueError("path is not an allowed task file")
        root = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            flags = (os.O_RDWR if write else os.O_RDONLY) | os.O_NOFOLLOW | os.O_NONBLOCK
            fd = os.open(name, flags, dir_fd=root)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                os.close(fd)
                raise ValueError("task file must be a regular, unlinked file")
            return fd
        finally:
            os.close(root)

    def read(self, name):
        fd = self._open(name)
        with os.fdopen(fd, "rb") as source:
            data = source.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise ValueError("task file exceeds byte limit")
        return data.decode("utf-8")

    def write(self, name, content):
        if not isinstance(content, str) or len(content.encode()) > MAX_FILE_BYTES:
            raise ValueError("content must be bounded UTF-8 text")
        fd = self._open(name, write=True)
        with os.fdopen(fd, "wb") as target:
            target.truncate(0)
            target.write(content.encode())
            target.flush()
            os.fsync(target.fileno())

    def hashes(self):
        return {name: hashlib.sha256(self.read(name).encode()).hexdigest() for name in sorted(self.editable)}
