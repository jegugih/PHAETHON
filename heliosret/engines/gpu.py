""" pycuda (HELIOS) next to other CUDA libraries in one process. Call one of these before helios_api is imported; each
replaces pycuda.autoinit.
  make_own_context():      pycuda in a context of its own, current only inside `with guard:`; the other libraries keep
                           the primary context (default). Returned current: release() it once HELIOS is set up.
  share_primary_context(): all on the device's primary context. """
import sys
import types
import atexit


def _install(context, device, primary):
    """ installs a pycuda.autoinit module with this context and device; returns it """
    import pycuda
    module = types.ModuleType("pycuda.autoinit")
    module.context, module.device, module.primary = context, device, primary
    sys.modules["pycuda.autoinit"] = module
    pycuda.autoinit = module
    return module


def _get_installed(primary):
    """ returns the pycuda.autoinit module installed before (None if none), which must share the primary context or
    not as asked """
    module = sys.modules.get("pycuda.autoinit")
    if module is None:
        return None
    if getattr(module, "primary", None) is not primary:
        raise RuntimeError("pycuda.autoinit is already set up differently: create every Forward with the same "
                           "gpu_context, and let PHAETHON initialize CUDA before importing helios_api")
    return module


class ContextGuard:
    """ `with guard:` makes pycuda's context current (reentrant) """

    def __init__(self, context, depth):
        self.context, self.depth = context, depth

    def __enter__(self):
        if self.depth == 0:
            self.context.push()
        self.depth += 1
        return self

    def __exit__(self, *exc):
        self.depth -= 1
        if self.depth == 0:
            import pycuda.driver as cuda
            cuda.Context.pop()

    def release(self):
        """ leaves the context however often it was entered """
        while self.depth:
            self.__exit__()


class _NoGuard:
    """ the guard of the shared primary context: nothing to push or pop """

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def release(self):
        """ does nothing (the primary context stays current) """


def make_own_context(device=0):
    """ returns the guard of pycuda's own context on device (made once per process; current on return) """
    module = _get_installed(False)
    if module is not None:
        return module.guard
    import pycuda.driver as cuda
    cuda.init()
    gpu = cuda.Device(device)
    context = gpu.make_context()
    guard = ContextGuard(context, 1)

    def finish():
        from pycuda.tools import clear_context_caches
        try:
            if guard.depth == 0:
                context.push()
            context.pop()
        except cuda.Error:
            pass
        clear_context_caches()

    atexit.register(finish)
    _install(context, gpu, False).guard = guard
    return guard


def share_primary_context(device=0):
    """ makes the device's primary context pycuda's (once per process); returns a guard that does nothing """
    module = _get_installed(True)
    if module is not None:
        return _NoGuard()
    import pycuda.driver as cuda
    cuda.init()
    gpu = cuda.Device(device)
    context = gpu.retain_primary_context()
    context.push()

    def finish():
        from pycuda.tools import clear_context_caches
        try:
            context.pop()
        except cuda.Error:
            pass
        clear_context_caches()

    atexit.register(finish)
    _install(context, gpu, True)
    return _NoGuard()


class InContext:
    """ proxy: every method call of obj runs inside `with guard:` """

    def __init__(self, obj, guard):
        object.__setattr__(self, "_obj", obj)
        object.__setattr__(self, "_guard", guard)

    def __getattr__(self, name):
        attribute = getattr(self._obj, name)
        if not callable(attribute):
            return attribute
        guard = self._guard

        def call(*args, **kwargs):
            with guard:
                return attribute(*args, **kwargs)
        return call

    def __setattr__(self, name, value):
        setattr(self._obj, name, value)
