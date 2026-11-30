import csv
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'data' / 'sqlite' / 'social_media.sqlite'
DATABASE = ROOT / 'data' / 'duckdb' / 'social_media.duckdb'
PARQUET = ROOT / 'data' / 'parquet' / 'social_media'
LABELS = ROOT / 'sema_experiment' / 'filter_map' / 'labels'
EXPECTED = {'twitter': 99901, 'user': 99260, 'location': 6211}
Q16 = '''SELECT t.TweetID FROM twitter t JOIN "user" u
ON t.UserID = u.UserID
WHERE u.Gender = 'Female' AND t.TweetID IS NOT NULL
AND t.Sentiment = 0.0 AND Klout > 50'''


def ident(value):
    return '"' + value.replace('"', '""') + '"'


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def duck_type(declared):
    declared = declared.upper()
    if 'INT' in declared or declared == 'BOOLEAN':
        return 'BIGINT'
    if any(t in declared for t in ('CHAR', 'CLOB', 'TEXT', 'DATE', 'TIME')):
        return 'VARCHAR'
    if any(t in declared for t in ('REAL', 'FLOA', 'DOUB', 'NUMERIC', 'DECIMAL')):
        return 'DOUBLE'
    if 'BLOB' in declared:
        return 'BLOB'
    raise ValueError(f'Unsupported SQLite column type: {declared!r}')


def read_ids(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        ids = [row['twitter_id'] for row in csv.DictReader(f)]
    if len(ids) != len(set(ids)) or any(not item for item in ids):
        raise ValueError(f'Duplicate or empty tweet IDs in {path}')
    return set(ids)


def verify_ids(rows, reference, stage):
    ids = [str(row[0]) for row in rows]
    actual = set(ids)
    if len(ids) != len(actual) or actual != reference:
        raise RuntimeError(f'{stage}: {len(ids)} rows, {len(actual)} unique IDs; '
                           f'{len(reference - actual)} missing and {len(actual - reference)} extra IDs')
    print(f'{stage}: all {len(ids):,} eligible tweet IDs match the archive', flush=True)


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(f'Place the downloaded SQLite file at {SOURCE}')
    reference = read_ids(LABELS / 'all' / 'q16_all.csv')
    positives = read_ids(LABELS / 'label' / 'q16_label.csv')
    if len(reference) != 1030 or len(positives) != 133 or not positives <= reference:
        raise RuntimeError('Unexpected Q16 reference labels or input IDs')
    if DATABASE.exists() or PARQUET.exists():
        raise FileExistsError('Conversion output already exists. Move it aside before rerunning.')
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    PARQUET.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT / 'data') as tmp:
        stage = Path(tmp)
        staged_db = stage / DATABASE.name
        staged_pq = stage / 'parquet'
        staged_pq.mkdir()
        with sqlite3.connect(SOURCE.as_uri() + '?mode=ro', uri=True) as src:
            if src.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
                raise RuntimeError('SQLite integrity check failed')
            verify_ids(src.execute(Q16).fetchall(), reference, 'SQLite')
            with duckdb.connect(str(staged_db)) as dst:
                for table, expected in EXPECTED.items():
                    t = ident(table)
                    source_count = src.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]
                    if source_count != expected:
                        raise RuntimeError(f'{table}: expected {expected} rows, found {source_count}')
                    columns = src.execute(f'PRAGMA table_info({t})').fetchall()
                    schema = ', '.join(f'{ident(c[1])} {duck_type(c[2])}' for c in columns)
                    dst.execute(f'CREATE TABLE {t} ({schema})')
                    cursor = src.execute(f'SELECT * FROM {t}')
                    placeholders = ', '.join('?' for _ in columns)
                    dst.execute('BEGIN TRANSACTION')
                    try:
                        while batch := cursor.fetchmany(10000):
                            dst.executemany(f'INSERT INTO {t} VALUES ({placeholders})', batch)
                        dst.execute('COMMIT')
                    except Exception:
                        dst.execute('ROLLBACK')
                        raise
                    out = literal(staged_pq / f'{table}.parquet')
                    dst.execute(f'COPY {t} TO {out} (FORMAT PARQUET)')
                    pq = f'read_parquet({out})'
                    for relation in (t, pq):
                        if dst.execute(f'SELECT COUNT(*) FROM {relation}').fetchone()[0] != source_count:
                            raise RuntimeError(f'Row count mismatch for {table}')
                    for left, right in ((t, pq), (pq, t)):
                        if dst.execute(f'SELECT COUNT(*) FROM (SELECT * FROM {left} EXCEPT ALL SELECT * FROM {right})').fetchone()[0]:
                            raise RuntimeError(f'Parquet content mismatch for {table}')
                    print(f'{table}: {source_count:,} rows verified', flush=True)
                    dst.execute(f'CREATE TEMP VIEW {ident("pq_" + table)} AS SELECT * FROM {pq}')
                verify_ids(dst.execute(Q16).fetchall(), reference, 'DuckDB')
                pq_query = Q16.replace('FROM twitter t', 'FROM pq_twitter t').replace('JOIN "user" u', 'JOIN pq_user u')
                verify_ids(dst.execute(pq_query).fetchall(), reference, 'Parquet')
        staged_db.rename(DATABASE)
        staged_pq.rename(PARQUET)
    print(f'Reference-positive tweets: {len(positives)}')
    print(f'DuckDB: {DATABASE}')
    print(f'Parquet: {PARQUET}')
    print('Conversion complete.')


if __name__ == '__main__':
    main()
