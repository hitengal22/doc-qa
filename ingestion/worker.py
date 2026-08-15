from __future__ import annotations

import json
import os
import tempfile
import pika
import threading
import functools
from ingestion.pipeline import ingest_file
from ingestion.store import (ensure_document, get_conn, init_schema,
                             set_status, store_chunks)

RABBITMQ_URL = os.getenv("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/")
INGEST_EXCHANGE = "ingestion.direct"
INGEST_QUEUE = "document.ingest"
INGEST_ROUTING_KEY = "ingest"
DLX_EXCHANGE = "ingestion.dlx"
DLQ_QUEUE = "document.ingest.dead"

# One long-lived DB connection for the worker process.
_conn = None


def db():
    global _conn
    if _conn is None or _conn.closed:
        _conn = get_conn()
    return _conn

def _ack(ch, delivery_tag):
    if ch.is_open:
        ch.basic_ack(delivery_tag=delivery_tag)

def _nack(ch, delivery_tag):
    if ch.is_open:
        ch.basic_nack(delivery_tag=delivery_tag, requeue=False) # for DLQ


def _download_to_temp(storage_url: str) -> str:
    """Fetch the file to a local temp path. Swap in real S3 download here."""
    if storage_url.startswith("s3://"):
        import boto3
        _, _, rest = storage_url.partition("s3://")
        bucket, _, key = rest.partition("/")
        fd, tmp = tempfile.mkstemp(suffix=os.path.splitext(key)[1])
        os.close(fd)
        boto3.client("s3").download_file(bucket, key, tmp)
        return tmp
    return storage_url 

def _run_job(connection, ch, delivery_tag, body) -> None:
    """Run a single ingestion job in a separate thread."""
    job = None
    try:
        job = json.loads(body)
        _process(job)
        connection.add_callback_threadsafe(functools.partial(_ack, ch, delivery_tag))
    except Exception as exc:
        print(f"[error] {exc!r} -> dead-lettering")
        try:
            if job and "documentId" in job:
                set_status(db(), job["documentId"], "failed", error=str(exc))

        except Exception:
            pass
        connection.add_callback_threadsafe(functools.partial(_nack, ch, delivery_tag))


def _process(job: dict) -> None:
    """The heavy pipeline. Runs in a worker thread, uses its OWN DB connection."""
    doc_id = job["documentId"]
    conn = db()
    try:
        ensure_document(conn, doc_id, job.get("filename", ""), job["fileType"])
        set_status(conn, doc_id, "processing")
 
        path = _download_to_temp(job["storageUrl"])
        chunks = ingest_file(document_id=doc_id, path=path, file_type=job["fileType"])
 
        if not chunks:
            set_status(conn, doc_id, "failed", error="no extractable content")
            print(f"[warn] document={doc_id} produced 0 chunks")
            return
 
        n = store_chunks(conn, chunks)
        set_status(conn, doc_id, "ready")
        print(f"[done] document={doc_id} -> {n} embedded chunks stored")
    finally:
        conn.close()


def _setup(channel) -> None:
    channel.exchange_declare(INGEST_EXCHANGE, "direct", durable=True)
    channel.exchange_declare(DLX_EXCHANGE, "fanout", durable=True)
    channel.queue_declare(DLQ_QUEUE, durable=True)
    channel.queue_bind(DLQ_QUEUE, DLX_EXCHANGE)
    channel.queue_declare(
        INGEST_QUEUE, durable=True,
        arguments={"x-dead-letter-exchange": DLX_EXCHANGE},
    )
    channel.queue_bind(INGEST_QUEUE, INGEST_EXCHANGE, INGEST_ROUTING_KEY)
    channel.basic_qos(prefetch_count=1)


def _on_message(connection, ch, method, _props, body) -> None:
    """Run on pika thread so it return to queue quickly. Offload to a worker thread."""
    threading.Thread(
        target=_run_job,
        args=(connection, ch, method.delivery_tag, body),
        daemon=True,
    ).start()

def main() -> None:
    init_schema(db())  # create tables/index on first run
    conn_params = pika.URLParameters(RABBITMQ_URL)
    connection = pika.BlockingConnection(conn_params)
    channel = connection.channel()
    _setup(channel)

    on_message = functools.partial(_on_message, connection)
    channel.basic_consume(INGEST_QUEUE, on_message)
    print("[worker] waiting for ingestion jobs. CTRL+C to exit.")
    try:
        channel.start_consuming()
    except KeyboardInterrupt:
        channel.stop_consuming()
    connection.close()


if __name__ == "__main__":
    main()