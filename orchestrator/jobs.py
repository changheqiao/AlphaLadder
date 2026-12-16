"""Bounded work queue. Agents take turns dispatching outstanding jobs."""
from collections import deque
from concurrent.futures import Future
from threading import Condition, Thread


class FairQueue:
    def __init__(self, workers):
        if workers < 1:
            raise ValueError("At least one queue worker is required")
        self._pending = {}
        self._ready = deque()
        self._closed = False
        self._condition = Condition()
        self._threads = [Thread(target=self._run, name=f"qr-job-{i}") for i in range(workers)]
        for thread in self._threads:
            thread.start()

    def submit(self, agent, task):
        future = Future()
        with self._condition:
            if self._closed:
                raise RuntimeError("Job queue is closed")
            if agent not in self._pending:
                self._pending[agent] = deque()
                self._ready.append(agent)
            self._pending[agent].append((future, task))
            self._condition.notify()
        return future

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._ready or self._closed)
                if not self._ready:
                    return
                agent = self._ready.popleft()
                future, task = self._pending[agent].popleft()
                if self._pending[agent]:
                    self._ready.append(agent)
                else:
                    del self._pending[agent]
            try:
                future.set_result(task())
            except Exception as exc:
                future.set_exception(exc)

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        for thread in self._threads:
            thread.join()


def _initialize_evaluator(root, start, end, model, cache, timeout, worker_command):
    from qrbase import pipeline
    from qrbase.cv import Evaluator

    global _process_evaluator
    _process_evaluator = Evaluator(pipeline.load_data("dev", start, end, root=root), model, cache,
                                   timeout=timeout, worker_command=worker_command)


def _evaluate(sources, folds):
    return _process_evaluator.evaluate(sources, folds)


def _quick(source, days):
    return _process_evaluator.quick(source, days)


class EvaluationWorkers:
    """Open the read-only store once per worker process; the OS shares its mapped pages."""
    def __init__(self, evaluator, workers):
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context

        if len(evaluator.market.stores) != 1 or evaluator.market.stores[0].split == "oos":
            raise ValueError("Trial job workers require one development-side store")
        self.pool = ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn"), initializer=_initialize_evaluator,
            initargs=(evaluator.market.stores[0].root, evaluator.data.days[0], evaluator.data.days[-1],
                      evaluator.model, evaluator.cache, evaluator.timeout, evaluator.worker_command),
        )

    def evaluate(self, sources, folds=None):
        return self.pool.submit(_evaluate, sources, folds).result()

    def evaluate_many(self, source_sets):
        """CV scores of several factor sets at once, in order, spread over the worker processes."""
        futures = [self.pool.submit(_evaluate, list(sources), None) for sources in source_sets]
        return [future.result() for future in futures]

    def quick(self, source, days=None):
        return self.pool.submit(_quick, source, days).result()

    def close(self):
        self.pool.shutdown()
