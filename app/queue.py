"""Job queue. Redis + RQ in production (many workers); thread pool when REDIS_URL is unset."""
from concurrent.futures import ThreadPoolExecutor
from . import config

_pool = ThreadPoolExecutor(max_workers=2)

def enqueue(media_id: str):
    if config.REDIS_URL:
        from redis import Redis
        from rq import Queue, Retry
        q = Queue("media", connection=Redis.from_url(config.REDIS_URL))
        q.enqueue("app.pipeline.process_media", media_id,
                  retry=Retry(max=2, interval=[15, 60]), job_timeout=3600)
    else:
        from .pipeline import process_media
        def run():
            try: process_media(media_id)
            except Exception: pass  # already recorded as failed in the DB
        _pool.submit(run)

def mode() -> str:
    return "redis" if config.REDIS_URL else "inprocess"
