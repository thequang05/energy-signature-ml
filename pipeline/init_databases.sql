\getenv load_password LOAD_DB_PASSWORD
\getenv airflow_password AIRFLOW_DB_PASSWORD

CREATE ROLE ingest LOGIN PASSWORD :'load_password';
CREATE ROLE airflow LOGIN PASSWORD :'airflow_password';
CREATE DATABASE energy OWNER ingest;
CREATE DATABASE airflow OWNER airflow;
REVOKE CONNECT ON DATABASE energy FROM PUBLIC;
REVOKE CONNECT ON DATABASE airflow FROM PUBLIC;
