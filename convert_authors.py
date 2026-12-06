"""Convert the freshly downloaded BIRD `authors` SQLite database to Parquet (+ a Sema-readable DuckDB file).

  ~/miniforge3/envs/sema-v2/bin/python -I convert_authors.py

Input : data/sqlite/authors.sqlite  (BIRD train split, downloaded from
        https://huggingface.co/datasets/prem-research/birdbench/resolve/main/train/train_databases/authors/authors.sqlite)
Output: data/parquet/authors/<Table>.parquet
        data/duckdb/authors.duckdb  (written by the Sema binary itself inside the `sema-v2` container,
                                     because Sema is DuckDB v1.2.2 and cannot read newer storage files)
Both outputs are checked against the authors' candidate-ID lists for Q19/Q20
(Sema/sema_experiment/filter_aggregate/labels/all_ids/q19_all_ids.csv, q20_all_ids.csv).
"""
import hashlib
import sqlite3
import subprocess
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'data' / 'sqlite' / 'authors.sqlite'
SOURCE_SHA256 = '72f3c288aab05bcfdeae92dbb419e6d8468f63c7b36813b09ea1be2b9956b72f'  # HF LFS oid
PARQUET = ROOT / 'data' / 'parquet' / 'authors'
DATABASE = ROOT / 'data' / 'duckdb' / 'authors.duckdb'
LABELS = ROOT / 'Sema' / 'sema_experiment' / 'filter_aggregate' / 'labels'
CONTAINER = 'sema-v2'
HOST_IN_CONTAINER = '/host'  # ROOT is mounted here
SEMA_BIN = '/work/Sema/build/release/duckdb'

EXPECTED = {'Author': 247030, 'Conference': 4545, 'Journal': 15151, 'Paper': 2254920, 'PaperAuthor': 2315574}
SCHEMAS = {
    'Author': [('Id', pa.int64()), ('Name', pa.string()), ('Affiliation', pa.string())],
    'Conference': [('Id', pa.int64()), ('ShortName', pa.string()), ('FullName', pa.string()), ('HomePage', pa.string())],
    'Journal': [('Id', pa.int64()), ('ShortName', pa.string()), ('FullName', pa.string()), ('HomePage', pa.string())],
    'Paper': [('Id', pa.int64()), ('Title', pa.string()), ('Year', pa.int64()), ('ConferenceId', pa.int64()),
              ('JournalId', pa.int64()), ('Keyword', pa.string())],
    'PaperAuthor': [('PaperId', pa.int64()), ('AuthorId', pa.int64()), ('Name', pa.string()),
                    ('Affiliation', pa.string())],
}
# Structured parts of the original Sema queries (sema_experiment/filter_aggregate/queries/sema/q19.sql, q20.sql)
Q19 = """SELECT p.Id AS id FROM Paper p JOIN Journal j ON j.Id = p.JournalId
WHERE p.Year BETWEEN 2000 AND 2011 AND j.ShortName IN ('TODS','VLDB','TKDE','JDM','DKE')
AND p.Keyword IS NOT NULL"""
Q20 = """SELECT p.Id AS id FROM Paper p JOIN Conference c ON p.ConferenceId = c.Id
SEMI JOIN (SELECT DISTINCT pa.PaperId FROM PaperAuthor pa WHERE pa.AuthorId IS NOT NULL
  AND (LOWER(COALESCE(pa.Affiliation,'')) LIKE '%institute%' OR LOWER(pa.Affiliation) LIKE '%laboratory%'
       OR LOWER(pa.Affiliation) LIKE '%research center%')) f
ON p.Id = f.PaperId AND p.Keyword IS NOT NULL AND length(p.Keyword) > 0"""


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def reference(q):
    ids = pd.read_csv(LABELS / 'all_ids' / f'{q}_all_ids.csv', dtype=str)['id'].str.strip()
    if ids.duplicated().any():
        raise RuntimeError(f'duplicate IDs in {q}_all_ids.csv')
    return set(ids)


def check(ids, q, stage):
    got = [str(i) for i in ids]
    ref = reference(q)
    if len(got) != len(set(got)) or set(got) != ref:
        raise RuntimeError(f'{stage} {q}: {len(got)} rows; {len(ref - set(got))} missing, {len(set(got) - ref)} extra')
    print(f'{stage} {q}: all {len(got):,} candidate IDs match {q}_all_ids.csv', flush=True)


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(f'Download authors.sqlite to {SOURCE} first')
    if sha256(SOURCE) != SOURCE_SHA256:
        raise RuntimeError('authors.sqlite checksum mismatch')
    if PARQUET.exists() or DATABASE.exists():
        raise FileExistsError('Output already exists; move it aside before rerunning')
    PARQUET.mkdir(parents=True)
    DATABASE.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(SOURCE.as_uri() + '?mode=ro', uri=True) as src:
        if src.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
            raise RuntimeError('SQLite integrity check failed')
        check([r[0] for r in src.execute(Q19.replace('SEMI JOIN', 'JOIN'))], 'q19', 'SQLite')
        q20_sqlite = Q20.replace('SEMI JOIN', 'JOIN').replace('ON p.Id = f.PaperId AND', 'ON p.Id = f.PaperId WHERE')
        check([r[0] for r in src.execute(q20_sqlite)], 'q20', 'SQLite')
        for table, cols in SCHEMAS.items():
            df = pd.read_sql_query(f'SELECT * FROM "{table}"', src)
            if len(df) != EXPECTED[table] or list(df.columns) != [c for c, _ in cols]:
                raise RuntimeError(f'{table}: unexpected shape/columns {df.shape} {list(df.columns)}')
            arrays = []
            for c, t in cols:
                s = df[c]
                if t == pa.int64():
                    arrays.append(pa.array(pd.to_numeric(s, errors='raise').astype('Int64'), type=t))
                else:
                    arrays.append(pa.array([None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
                                            for v in s], type=t))
            pq.write_table(pa.Table.from_arrays(arrays, names=[c for c, _ in cols]), PARQUET / f'{table}.parquet')
            print(f'{table}: {len(df):,} rows -> parquet', flush=True)

    with duckdb.connect() as con:
        for table in SCHEMAS:
            con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{PARQUET / (table + '.parquet')}')")
            if con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0] != EXPECTED[table]:
                raise RuntimeError(f'{table}: parquet row count mismatch')
        check([r[0] for r in con.execute(Q19).fetchall()], 'q19', 'Parquet')
        check([r[0] for r in con.execute(Q20).fetchall()], 'q20', 'Parquet')

    # Build the DuckDB file with the Sema binary (v1.2.2 storage) inside the container.
    rel = DATABASE.relative_to(ROOT)
    sql = ''.join(f"CREATE TABLE {t} AS SELECT * FROM read_parquet('{HOST_IN_CONTAINER}/{(PARQUET / (t + '.parquet')).relative_to(ROOT)}');\n"
                  for t in SCHEMAS)
    tmp_db = f'/tmp/authors.duckdb'
    subprocess.run(['docker', 'exec', '-i', CONTAINER, 'bash', '-lc', f'rm -f {tmp_db} && {SEMA_BIN} {tmp_db}'],
                   input=sql, text=True, check=True)
    for q, query in (('q19', Q19), ('q20', Q20)):
        out = subprocess.run(['docker', 'exec', '-i', CONTAINER, SEMA_BIN, '-readonly', '-csv', '-noheader', tmp_db],
                             input=query + ';\n', text=True, check=True, capture_output=True).stdout.split()
        check(out, q, 'Sema-DuckDB')
    counts = subprocess.run(['docker', 'exec', '-i', CONTAINER, SEMA_BIN, '-readonly', '-csv', '-noheader', tmp_db],
                            input=''.join(f'SELECT COUNT(*) FROM {t};\n' for t in SCHEMAS), text=True, check=True,
                            capture_output=True).stdout.split()
    if [int(c) for c in counts] != list(EXPECTED.values()):
        raise RuntimeError(f'Sema-DuckDB row counts {counts}')
    subprocess.run(['docker', 'exec', CONTAINER, 'cp', tmp_db, f'{HOST_IN_CONTAINER}/{rel}'], check=True)
    print(f'Parquet: {PARQUET}\nDuckDB : {DATABASE}\nConversion complete.')


if __name__ == '__main__':
    main()
