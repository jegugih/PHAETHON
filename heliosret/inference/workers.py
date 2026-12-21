"""Spawn workers with one independent likelihood and CUDA context each."""
import multiprocessing as mp


_WORKER = None


def _set_up_worker(builder, kwargs):
    """ builds the PosteriorSampler of a worker process """
    global _WORKER
    _WORKER = builder(**kwargs)


def _calculate_worker_loglike(theta):
    """ returns (ln L, blobs) of theta from the worker's PosteriorSampler """
    return _WORKER.calculate_loglike(theta)


class HeliosPool:
    """ spawn pool whose workers each build their own PosteriorSampler (HELIOS needs one CUDA context per process):
    builder(**kwargs) -> PosteriorSampler, an importable function. Points are passed one at a time. For the
    likelihood only: nautilus.Sampler(pool=(HeliosPool, None)) """

    def __init__(self, n, builder, **kwargs):
        self._pool = mp.get_context("spawn").Pool(n, initializer=_set_up_worker, initargs=(builder, kwargs))
        self._processes = n

    def map(self, func, iterable):
        """ returns (ln L, blobs) of each point (the pool interface of nautilus; func is the workers' own) """
        return self._pool.map(_calculate_worker_loglike, list(iterable), chunksize=1)

    def close(self):
        """ closes the pool and waits for its workers """
        self._pool.close()
        self._pool.join()


def make_sampler(description):
    """ returns the PosteriorSampler of a Retrieval description (the builder of HeliosPool workers) """
    from ..io.descriptions import make_retrieval
    return make_retrieval(description).sampler
