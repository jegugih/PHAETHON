""" identifies the version of an input file behind an in-memory table """
from pathlib import Path
from stat import S_ISREG
from time import time_ns

SMALL_TABLE_BYTES = 64 * 1024    # compare small files directly, including elemental abundances
TIMESTAMP_WINDOW_NS = 2_000_000_000  # allow for filesystems with two-second timestamp resolution


def get_file_version(path):
    """ returns the input file identity and a discriminator for same-timestamp rewrites """
    path = Path(path).expanduser().resolve()
    info = path.stat()

    # Even nanosecond timestamps can be identical for two successive writes.
    # Avoid caching newly written large grids until their timestamp has settled.
    content = None
    if S_ISREG(info.st_mode):
        if info.st_size <= SMALL_TABLE_BYTES:
            content = path.read_bytes()
        elif time_ns() - max(info.st_mtime_ns, info.st_ctime_ns) < TIMESTAMP_WINDOW_NS:
            content = object()
    return path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, content
