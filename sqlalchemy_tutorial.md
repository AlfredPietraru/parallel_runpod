SQL Alchemy:
-> working with databases in Python
major components:
SQL Alchemy ORM -> object relational mapper (ORM)
SQL Alchemy Core -> Schema/Types, SQL Expression Language, Engine -> (connection Pooling, Dialect)

object relational mapper (ORM) / Core
SQL Expression language -> command oriented
ORM -> state oriented

object relational mapping -> work with database using objects instead of raw SQL queries
with ORM using sql alchemy -> you use only python code 
switch from PostgressSQL , MySQL, SQLite with minimal changes in sqlalchemy
ORM handles everything -> safer against sql injection attacks
ORM -> for most operations
raw SQL for critical complex, tasks

sqlalchemy.orm namespace
or sqlalchemy normal  

Engine -> central source of connection to a particular database,
connection pool (if you have multiple different connections to the database, keeps track of them?)
structure created only once for a particular database server, 