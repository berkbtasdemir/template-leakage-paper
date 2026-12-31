import pyarrow.parquet as q,glob
for f in glob.glob('*.parquet')+glob.glob('*raw*/**/*.parquet',recursive=True)[:3]+glob.glob('data/**/*.parquet',recursive=True)[:5]:
    m=q.ParquetFile(f); print(f,m.metadata.num_rows,m.schema_arrow.names)
