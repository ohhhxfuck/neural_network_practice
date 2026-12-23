"""Producer/consumer pipeline with threads and an asynchronous process pool."""

from multiprocessing import get_context
from queue import Queue
from threading import Lock, Thread, current_thread
import logging

import numpy as np

from part2_prepare.app.scanner import PrepareError, read_image, scan_files
from .augment import augment


def sequential(paths, size, seed):
    """Read and augment each image sequentially, preserving sorted order."""
    return np.concatenate([
        augment((index, read_image(path, size), seed))[1]
        for index, path in enumerate(paths)
    ])


def parallel(path, extensions, size, seed, readers, workers):
    """Use one producer, reader threads and pool workers with callbacks."""
    if readers <= 0 or workers <= 0:
        raise PrepareError("Readers and workers must be positive.")
    paths_queue = Queue()
    arrays_queue = Queue()
    lock = Lock()
    errors = []
    results = {}
    count = 0
    paths = []

    def producer():
        """Queue paths and one stop marker per reader."""
        try:
            paths.extend(scan_files(path, extensions))
            for index, file_path in enumerate(paths):
                paths_queue.put((index, file_path))
            logging.info("Producer queued %d paths", len(paths))
        except (PrepareError, OSError, MemoryError) as error:
            with lock:
                errors.append(str(error))
        finally:
            for _ in range(readers):
                paths_queue.put(None)

    def consumer():
        """Read images until sentinel; notify main when reader has stopped."""
        nonlocal count
        try:
            while True:
                item = paths_queue.get()
                try:
                    if item is None:
                        return
                    index, path = item
                    image = read_image(path, size)
                    with lock:
                        count += 1
                        logging.info("Reader %s: %s (%d/%d)",
                                     current_thread().name,
                                     path.name, count, len(paths))
                    arrays_queue.put((index, image, seed))
                except (PrepareError, OSError, ValueError,
                        MemoryError) as error:
                    with lock:
                        errors.append(str(error))
                finally:
                    paths_queue.task_done()
        finally:
            arrays_queue.put(None)

    def receive(result):
        """Collect results in the parent process callback thread."""
        index, array = result
        with lock:
            results[index] = array

    def receive_error(error):
        """Collect a worker process failure without hiding it."""
        with lock:
            errors.append(str(error))

    producer_thread = Thread(target=producer, name="producer")
    reader_threads = [
        Thread(target=consumer, name=f"reader-{index + 1}")
        for index in range(readers)
    ]
    pool = get_context("spawn").Pool(processes=workers)
    started = []
    try:
        for thread in reader_threads + [producer_thread]:
            thread.start()
            started.append(thread)
        finished = 0
        while finished < readers:
            task = arrays_queue.get()
            if task is None:
                finished += 1
            else:
                pool.apply_async(augment, (task,), callback=receive,
                                 error_callback=receive_error)
        paths_queue.join()
        pool.close()
        pool.join()
    except BaseException:
        # Ensure processes terminate if interrupted; queues are unbounded,
        # so reader threads can complete even if the main loop stops.
        pool.terminate()
        pool.join()
        raise
    finally:
        if producer_thread not in started:
            for _ in reader_threads:
                paths_queue.put(None)
        for thread in started:
            thread.join()
    if errors:
        raise PrepareError("; ".join(errors))
    if count != len(paths) or len(results) != len(paths):
        raise PrepareError("Incomplete processing.")
    logging.info("All reader threads and worker processes finished.")
    return np.concatenate([results[index] for index in range(len(paths))])


