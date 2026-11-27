"""Convert the original BIRD movies_4 SQLite database for Sema and LOTUS.
Run from the project root: python convert_movies_4.py
Requires duckdb==1.2.2 (the version reported in the Sema paper).
"""
import csv
import io
import sqlite3
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'data' / 'sqlite' / 'movies_4.sqlite'
DB = ROOT / 'data' / 'duckdb' / 'movies_4.duckdb'
PARQUET = ROOT / 'data' / 'parquet' / 'movies_4'
LABEL = 'sema_experiment/map_map/labels/q15_label.csv'
TYPE_MAP = {'INTEGER': 'BIGINT', 'REAL': 'DOUBLE', 'TEXT': 'VARCHAR', 'DATE': 'VARCHAR'}
Q15 = """SELECT m.movie_id FROM movie m
WHERE EXISTS (SELECT 1 FROM production_country pc JOIN country c
 ON pc.country_id = c.country_id WHERE pc.movie_id = m.movie_id
 AND c.country_iso_code = 'US')
AND m.release_date BETWEEN '2000-01-01' AND '2015-12-31'
AND m.vote_average > 6.0 AND length(m.overview) < 255"""

def ident(s):
    return '"' + s.replace('"', '""') + '"'

def sql_string(s):
    return "'" + str(s).replace("'", "''") + "'"

def reference_ids():
    if (ROOT / LABEL).is_file():
        with (ROOT / LABEL).open(encoding='utf-8-sig', newline='') as f:
            return {int(r['movie_id']) for r in csv.DictReader(f)}
    if (ROOT / 'sema_experiment.zip').is_file():
        with zipfile.ZipFile(ROOT / 'sema_experiment.zip') as z:  # noqa: SIM117
            with io.TextIOWrapper(z.open(LABEL), encoding='utf-8-sig', newline='') as f:
                return {int(r['movie_id']) for r in csv.DictReader(f)}
    return None

def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(f'Put movies_4.sqlite next to this script: {SOURCE}')
    import duckdb
    DB.parent.mkdir(parents=True, exist_ok=True)
    PARQUET.mkdir(parents=True, exist_ok=True)
    if DB.exists() or any(PARQUET.glob('*.parquet')):
        raise FileExistsError('Output already exists. Move or remove the generated DuckDB/Parquet files before rerunning.')
    with sqlite3.connect(SOURCE.as_uri() + '?mode=ro', uri=True) as src:
        if src.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
            raise RuntimeError('SQLite integrity check failed')
        ids = {r[0] for r in src.execute(Q15)}
        if len(ids) != 641:
            raise RuntimeError(f'Expected 641 Q15 IDs; found {len(ids)}')
        ref = reference_ids()
        if ref is not None and ids != ref:
            raise RuntimeError('SQLite Q15 IDs do not match reference labels')
        print(f'SQLite Q15: {len(ids)} IDs; reference check: {"passed" if ref is not None else "not available"}', flush=True)
        tables = [r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        with duckdb.connect(str(DB)) as dst:
            for table in tables:
                t = ident(table)
                columns = src.execute(f'PRAGMA table_info({t})').fetchall()
                schema = ', '.join(f'{ident(c[1])} {TYPE_MAP[c[2].upper()]}' for c in columns)
                dst.execute(f'CREATE TABLE {t} ({schema})')
                cursor = src.execute(f'SELECT * FROM {t}')
                insert = f'INSERT INTO {t} VALUES ({", ".join("?" for _ in columns)})'
                count = 0
                dst.execute('BEGIN TRANSACTION')
                try:
                    while batch := cursor.fetchmany(10000):
                        dst.executemany(insert, batch)
                        count += len(batch)
                    dst.execute('COMMIT')
                except Exception:
                    dst.execute('ROLLBACK')
                    raise
                out = sql_string(PARQUET / f'{table}.parquet')
                dst.execute(f'COPY {t} TO {out} (FORMAT PARQUET)')
                db_count = dst.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]
                pq_count = dst.execute(f'SELECT COUNT(*) FROM read_parquet({out})').fetchone()[0]
                if count != db_count or count != pq_count:
                    raise RuntimeError(f'Row count mismatch for {table}')
                for left, right in [(t, f'read_parquet({out})'), (f'read_parquet({out})', t)]:
                    if dst.execute(f'SELECT COUNT(*) FROM (SELECT * FROM {left} EXCEPT ALL SELECT * FROM {right})').fetchone()[0]:
                        raise RuntimeError(f'Parquet data mismatch for {table}')
                print(f'{table}: {count:,} rows verified', flush=True)
            if {r[0] for r in dst.execute(Q15).fetchall()} != ids:
                raise RuntimeError('DuckDB Q15 IDs do not match SQLite')
            for table in ('movie', 'production_country', 'country'):
                dst.execute(f'CREATE TEMP VIEW pq_{table} AS SELECT * FROM read_parquet({sql_string(PARQUET / (table + ".parquet"))})')
            pq_query = Q15.replace('FROM movie m', 'FROM pq_movie m').replace('FROM production_country pc', 'FROM pq_production_country pc').replace('JOIN country c', 'JOIN pq_country c')
            if {r[0] for r in dst.execute(pq_query).fetchall()} != ids:
                raise RuntimeError('Parquet Q15 IDs do not match SQLite')
    print(f'Conversion complete: {len(tables)} tables; Q15 IDs match across all three formats.')
    print(f'DuckDB: {DB}\nParquet: {PARQUET}')

if __name__ == '__main__':
    main()
