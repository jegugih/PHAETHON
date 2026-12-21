"""Track active GPU engines until explicit close or process shutdown."""
import atexit
import json
from pathlib import Path

from ..io.paths import HELIOS_DIR
from ..io.tables import get_file_version

_forwards = []                  # the engines made here and not closed yet (kept: their GPU arrays must be freed
                                # inside pycuda's context, which close() enters)
_exit_registered = False


def register_forward(forward):
    """ keeps an engine until it is closed, and closes those left at exit (registered after pycuda's context was set
    up, so it runs before the context is released) """
    global _exit_registered
    _forwards.append(forward)
    if not _exit_registered:
        atexit.register(close_forwards)
        _exit_registered = True


def close_forward(forward):
    """ frees the GPU memory of an engine """
    if any(forward is kept for kept in _forwards):
        _forwards[:] = [kept for kept in _forwards if kept is not forward]
        forward.close()


def close_forwards():
    """ frees the GPU memory of every engine made here """
    for forward in list(_forwards):
        close_forward(forward)


# Each prescribed pass supplies these planet-specific values explicitly.
COLUMN_OPTIONS = ("radius_planet", "surface_gravity", "orbital_distance")


def make_backend_key(param_file, gases, opacity_dir, star, post, settings, **options):
    """ identifies compatible serial HELIOS transmission passes within a single retrieval """
    defaults = {name: value for name, value in settings.items() if name not in COLUMN_OPTIONS}
    # Refuse to share custom, non-serializable options. HELIOS still receives them unchanged.
    try:
        configuration = json.dumps([gases, opacity_dir, star, post, defaults, options], sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return None
    files = [param_file, Path(HELIOS_DIR) / star[0],
             Path(HELIOS_DIR) / post.get("star_file", star[0]), post["opacity_dir"]]
    if opacity_dir is not None:
        files.append(opacity_dir)
    return configuration, tuple(get_file_version(path) for path in files)


class TransmissionBackend:
    """ owns a HELIOS opacity cache for sequential prescribed transit calculations """

    def __init__(self, engine, key):
        self.engine = engine
        self.key = key
        self.owners = 0

    def matches(self, key):
        """ checks that the same active backend can supply the requested opacity grids """
        return key is not None and self.engine is not None and self.key == key

    def acquire(self):
        """ keeps the backend open until the last atmosphere has closed """
        if self.engine is None:
            raise RuntimeError("the transmission backend has closed")
        self.owners += 1
        return self.engine

    def release(self):
        """ frees the GPU tables once, in the context of their owner """
        self.owners -= 1
        if not self.owners:
            engine, self.engine = self.engine, None
            engine.close()
