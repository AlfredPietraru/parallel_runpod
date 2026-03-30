def check_version():
    import sqlalchemy
    print(sqlalchemy.__version__) 

from sqlalchemy.orm import Session
from sqlalchemy import create_engine, text
engine = create_engine("sqlite+pysqlite:///:memory:", echo=True)
conn = engine.connect()
result = conn.execute(text("SELECT 'hello world'"))
print(result.all())