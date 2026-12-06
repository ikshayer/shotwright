"""Shared domain and orchestration backend."""

from .jobs.process_lifetime import ensure_process_job_object

# Every supported Python entry point imports this package before it can launch workers.
# Keep the returned Job Object handle alive for the process lifetime; closing it kills
# every worker that inherited job membership.
ensure_process_job_object()
