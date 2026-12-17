"""Creates the target database if it doesn't exist yet.

Postgres has no lazy-create-on-connect like MongoDB does — the wire protocol
requires naming an existing database to connect to, even to issue `CREATE
DATABASE` for a new one. This connects to the server's default `postgres`
maintenance database instead (same host/user/password) and creates the real
target database there if missing, so `make mlflow-up` doesn't need you to do
that by hand first.

Requires the connecting user to have CREATEDB privilege, and a `postgres`
database to exist on that server (true for a stock Postgres install).
"""

from __future__ import annotations

import sys
from urllib.parse import urlsplit, urlunsplit

import psycopg


def main() -> None:
    uri = sys.argv[1]
    parts = urlsplit(uri)
    dbname = parts.path.lstrip("/")
    if not dbname:
        raise SystemExit(f"no database name in {uri!r}")

    admin_uri = urlunsplit(parts._replace(path="/postgres"))

    with psycopg.connect(admin_uri, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,))
            if cur.fetchone() is None:
                cur.execute(f'CREATE DATABASE "{dbname}"')
                print(f"created database {dbname!r}")
            else:
                print(f"database {dbname!r} already exists")


if __name__ == "__main__":
    main()
