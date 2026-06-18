"""Persistence layer: SQLAlchemy models and session management.

Defaults to a local SQLite file so the API runs with zero services; the Docker stack overrides the URL
with PostgreSQL + PostGIS. Scenarios, runs, benchmark jobs, and the model registry are stored as rows
with JSON payloads, keeping the schema stable while the experiment metadata evolves."""
