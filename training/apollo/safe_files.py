"""Descriptor-relative file access that refuses symbolic links and open-time swaps."""
import os
try:
    import fcntl
except ImportError:  # pragma: no cover - unsupported non-POSIX runtime
    fcntl = None
import secrets
import stat
from contextlib import contextmanager
from pathlib import Path


SAFE_FILE_API = (
    os.name == "posix" and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")
    and os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd
    and os.rename in os.supports_dir_fd and os.unlink in os.supports_dir_fd
    and fcntl is not None
)


class UnsafeFileError(OSError):
    """A file entry was not a stable regular file or safe publication target."""


def _require_safe_api():
    if not SAFE_FILE_API:
        raise UnsafeFileError("Safe file access requires POSIX O_NOFOLLOW, O_DIRECTORY and dir_fd support.")


def _absolute_path(path):
    return Path(os.path.abspath(os.fspath(Path(path).expanduser())))


def _open_directory_chain(path):
    """Open every path component without following symbolic links."""
    _require_safe_api()
    absolute = _absolute_path(path)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(os.path.sep, flags)
    try:
        for component in absolute.parts[1:]:
            child = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except Exception:
        os.close(descriptor)
        raise


def _signature(info):
    return (int(info.st_dev), int(info.st_ino), int(info.st_mode), int(info.st_nlink),
            int(info.st_size), int(info.st_mtime_ns), int(info.st_ctime_ns))


def _entry_signature(directory_fd, name):
    try:
        info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise UnsafeFileError(f"Refusing symbolic link or non-regular file: {name}")
    return _signature(info)


@contextmanager
def open_regular_file(path, maximum_bytes=None):
    """Open a regular file no-follow and detect identity or metadata changes."""
    target = _absolute_path(path)
    parent_fd = _open_directory_chain(target.parent)
    descriptor = None
    try:
        before = _entry_signature(parent_fd, target.name)
        if before is None:
            raise FileNotFoundError(os.fspath(target))
        if maximum_bytes is not None and before[4] > int(maximum_bytes):
            raise UnsafeFileError(f"File exceeds configured size limit: {target}")
        flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
        descriptor = os.open(target.name, flags, dir_fd=parent_fd)
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or _signature(opened) != before:
            raise UnsafeFileError(f"File changed between inspection and open: {target}")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = None
            yield handle
            after = os.fstat(handle.fileno())
            current = _entry_signature(parent_fd, target.name)
            if current is None or current[:2] != (after.st_dev, after.st_ino) or _signature(after) != before:
                raise UnsafeFileError(f"File changed while being read: {target}")
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent_fd)


def read_regular_file(path, maximum_bytes):
    with open_regular_file(path, maximum_bytes=maximum_bytes) as handle:
        content = handle.read(int(maximum_bytes) + 1)
        if len(content) > int(maximum_bytes):
            raise UnsafeFileError(f"File exceeds configured size limit: {path}")
    return content


def atomic_write_file(path, writer, maximum_bytes=None, mode=0o600, replace_existing=True):
    """Write using a random exclusive temp descriptor; refuse detected target changes.

    The final destination check is immediately before rename. POSIX rename is not
    compare-and-swap, so another writer with directory access can still race in
    the narrow interval between the check and rename.
    """
    target = _absolute_path(path)
    parent_fd = _open_directory_chain(target.parent)
    temporary = None
    identity = None
    descriptor = None
    try:
        previous = _entry_signature(parent_fd, target.name)
        if previous is not None and not replace_existing:
            raise FileExistsError(os.fspath(target))
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        for _ in range(8):
            candidate = f".{target.name}.apollo-{secrets.token_hex(16)}.tmp"
            try:
                descriptor = os.open(candidate, flags, mode, dir_fd=parent_fd)
                temporary = candidate
                break
            except FileExistsError:
                continue
        if descriptor is None:
            raise UnsafeFileError(f"Could not allocate exclusive temporary file for {target}")
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
            raise UnsafeFileError("Temporary file is not a private regular file")
        identity = (opened.st_dev, opened.st_ino)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
            written = os.fstat(handle.fileno())
            if maximum_bytes is not None and written.st_size > int(maximum_bytes):
                raise UnsafeFileError(f"Output exceeds configured size limit: {target}")
            temp_entry = os.stat(temporary, dir_fd=parent_fd, follow_symlinks=False)
            if (not stat.S_ISREG(temp_entry.st_mode) or _signature(temp_entry) != _signature(written)
                    or temp_entry.st_nlink != 1):
                raise UnsafeFileError("Temporary file entry changed during write")
            if _entry_signature(parent_fd, target.name) != previous:
                raise UnsafeFileError(f"Destination changed during write; refusing to replace: {target}")
            os.rename(temporary, target.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            temporary = None
            try:
                os.fsync(parent_fd)
            except OSError:
                pass
            return written.st_size
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if temporary is not None:
            try:
                leftover = os.stat(temporary, dir_fd=parent_fd, follow_symlinks=False)
                if identity is None or (leftover.st_dev, leftover.st_ino) == identity:
                    os.unlink(temporary, dir_fd=parent_fd)
            except FileNotFoundError:
                pass
        os.close(parent_fd)


def write_regular_file(path, content, maximum_bytes=None):
    """Atomically replace a regular destination, refusing symlinks and partial output."""
    payload = bytes(content)
    return atomic_write_file(path, lambda handle: handle.write(payload), maximum_bytes=maximum_bytes)


def write_new_regular_file(path, content, maximum_bytes=None):
    """Publish a new file only if the destination was absent and remains unchanged."""
    payload = bytes(content)
    return atomic_write_file(
        path,
        lambda handle: handle.write(payload),
        maximum_bytes=maximum_bytes,
        replace_existing=False,
    )


def unlink_regular_file(path):
    """Remove one regular file using a pinned parent descriptor and no-follow checks."""
    target = _absolute_path(path)
    parent_fd = _open_directory_chain(target.parent)
    descriptor = None
    try:
        before = _entry_signature(parent_fd, target.name)
        if before is None:
            raise FileNotFoundError(os.fspath(target))
        flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
        descriptor = os.open(target.name, flags, dir_fd=parent_fd)
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or _signature(opened) != before:
            raise UnsafeFileError(f"File changed before safe removal: {target}")
        current = _entry_signature(parent_fd, target.name)
        if current != before:
            raise UnsafeFileError(f"File changed before safe removal: {target}")
        os.close(descriptor)
        descriptor = None
        os.unlink(target.name, dir_fd=parent_fd)
        try:
            os.fsync(parent_fd)
        except OSError:
            pass
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent_fd)


@contextmanager
def exclusive_file_lock(path):
    """Cooperative process lock; safe only while the containing directory is private."""
    target = _absolute_path(path)
    parent_fd = _open_directory_chain(target.parent)
    descriptor = None
    try:
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
        descriptor = os.open(target.name, flags, 0o600, dir_fd=parent_fd)
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
            raise UnsafeFileError(f"Lock file is not a private regular file: {target}")
        os.fchmod(descriptor, 0o600)
        entry = os.stat(target.name, dir_fd=parent_fd, follow_symlinks=False)
        if (entry.st_dev, entry.st_ino) != (opened.st_dev, opened.st_ino):
            raise UnsafeFileError(f"Lock file changed while opening: {target}")
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        current = os.stat(target.name, dir_fd=parent_fd, follow_symlinks=False)
        if stat.S_ISLNK(current.st_mode) or (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
            raise UnsafeFileError(f"Lock file entry changed while acquiring lock: {target}")
        yield
    finally:
        if descriptor is not None:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)
        os.close(parent_fd)
