"""EECE 693: background jobs, and a wait() that blocks until they have finished.

Loaded by prep.py and lib.py (exec'd into the notebook's globals). In the notebook:
    start('prep', job_all)       # cell 1: runs job_all() in a background thread and returns at once
    print(open('work/prep.log').read()[-1500:])   # cell 2: poll progress, re-run any time
    wait()                       # cell 3: blocks until every started job has finished; raises if one failed
start() refuses a second job with the same name while the first is still running, so re-running a cell
cannot start two copies that write the same files. Interrupting wait() stops the waiting, not the job:
call wait() again to keep waiting.
"""
import threading, time, traceback
_JOBS = globals().get('_JOBS', {})      # kept when this file is exec'd again, so running jobs are not lost

def start(name, fn, *args, **kwargs):
    t = _JOBS.get(name)
    if t is not None and t.is_alive():
        raise RuntimeError("job '%s' is still running: call wait() instead of starting it again" % name)
    box = {}
    def run():
        try: box['result'] = fn(*args, **kwargs)
        except BaseException as e: box['error'] = e; box['tb'] = traceback.format_exc()
    t = threading.Thread(target=run, name=name, daemon=True); t.box = box; t.t0 = time.time()
    _JOBS[name] = t; t.start()
    print("started job '%s'" % name, flush=True)
    return t

def wait(*names, poll=1.0):
    """Block until the named jobs (default: all started jobs) finish. Returns {name: result}; raises if any failed."""
    names = names or tuple(_JOBS)
    unknown = [n for n in names if n not in _JOBS]
    if unknown: raise KeyError('no such job: %s' % unknown)
    try:
        for n in names:
            while _JOBS[n].is_alive(): _JOBS[n].join(poll)
    except KeyboardInterrupt:
        print('stopped waiting; still running: %s. Call wait() again.' % [n for n in names if _JOBS[n].is_alive()], flush=True)
        raise
    done = {n: _JOBS.pop(n) for n in names}
    failed = [n for n, t in done.items() if 'error' in t.box]
    for n, t in done.items():
        print("job '%s' %s after %.0f s" % (n, 'FAILED' if n in failed else 'finished', time.time() - t.t0), flush=True)
    if failed:
        for n in failed: print(done[n].box['tb'], flush=True)
        raise RuntimeError('job(s) failed: %s (tracebacks above)' % failed)
    return {n: t.box.get('result') for n, t in done.items()}

def running():
    return [n for n, t in _JOBS.items() if t.is_alive()]
