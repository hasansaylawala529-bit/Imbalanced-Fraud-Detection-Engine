"""
High-Throughput ETL Pipeline for Loading PaySim Financial Data into Normalized 3NF MySQL Database.

Populates transaction_types lookup, accounts table, and relational transactions table
using SQLAlchemy + MySQL Connector executemany bulk inserting.
"""

import os
import sys
import time
import logging
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def get_db_engine(connect_to_db=True):
    """Load DB credentials from environment variables and create a SQLAlchemy engine."""
    load_dotenv()
    db_user = os.getenv("DB_USER", "root")
    db_pass = os.getenv("DB_PASSWORD", "")
    db_host = os.getenv("DB_HOST", "localhost")
    db_port = int(os.getenv("DB_PORT", "3306"))
    db_name = os.getenv("DB_NAME", "fraud_detection_db")

    if connect_to_db:
        url_obj = URL.create(
            drivername="mysql+mysqlconnector",
            username=db_user,
            password=db_pass,
            host=db_host,
            port=db_port,
            database=db_name
        )
    else:
        url_obj = URL.create(
            drivername="mysql+mysqlconnector",
            username=db_user,
            password=db_pass,
            host=db_host,
            port=db_port
        )
    return create_engine(url_obj, echo=False)


def initialize_schema(schema_path="sql/schema.sql"):
    """Ensure database exists and execute schema initialization SQL file."""
    load_dotenv()
    db_name = os.getenv("DB_NAME", "fraud_detection_db")
    
    # 1. Create DB if not exists
    server_engine = get_db_engine(connect_to_db=False)
    with server_engine.connect() as conn:
        conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{db_name}`;"))
        conn.commit()

    # 2. Re-create tables
    db_engine = get_db_engine(connect_to_db=True)
    if not os.path.exists(schema_path):
        logger.warning(f"Schema file not found at {schema_path}. Skipping schema execution.")
        return db_engine

    logger.info(f"Initializing database schema from {schema_path}...")
    with open(schema_path, "r", encoding="utf-8") as f:
        sql_commands = f.read().split(";")

    with db_engine.connect() as conn:
        for cmd in sql_commands:
            cmd = cmd.strip()
            if cmd:
                conn.execute(text(cmd))
        conn.commit()
    logger.info("Database schema successfully initialized.")
    return db_engine


def etl_load_data(csv_path="data/raw/paysim.csv", batch_size=50000):
    """
    High-performance ETL execution.
    """
    if not os.path.exists(csv_path):
        logger.error(f"Data file not found at {csv_path}. Please place raw dataset there first.")
        return False

    start_time = time.time()
    engine = initialize_schema()

    logger.info(f"Loading CSV dataset from {csv_path} into memory...")
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df):,} records in {time.time() - start_time:.2f} seconds.")

    raw_conn = engine.raw_connection()
    cursor = raw_conn.cursor()

    try:
        # Step 1: Insert transaction types
        logger.info("Populating transaction_types lookup table...")
        unique_types = list(df["type"].unique())
        type_insert_sql = "INSERT INTO transaction_types (type_name) VALUES (%s)"
        cursor.executemany(type_insert_sql, [(t,) for t in unique_types])
        raw_conn.commit()

        cursor.execute("SELECT type_name, type_id FROM transaction_types")
        type_dict = dict(cursor.fetchall())

        # Step 2: Insert unique accounts
        logger.info("Extracting unique account numbers...")
        all_accounts = pd.concat([df["nameOrig"], df["nameDest"]]).unique()
        logger.info(f"Found {len(all_accounts):,} unique accounts. Bulk inserting into accounts table...")

        acc_tuples = [(acc,) for acc in all_accounts]
        acc_insert_sql = "INSERT INTO accounts (account_number) VALUES (%s)"
        
        # Batch insert unique accounts
        for i in range(0, len(acc_tuples), batch_size):
            cursor.executemany(acc_insert_sql, acc_tuples[i:i + batch_size])
            raw_conn.commit()
            if (i + batch_size) % 500000 == 0 or (i + batch_size) >= len(acc_tuples):
                logger.info(f"Inserted {min(i + batch_size, len(acc_tuples)):,}/{len(acc_tuples):,} accounts...")

        logger.info("Building account ID lookup dictionary...")
        cursor.execute("SELECT account_number, account_id FROM accounts")
        acc_dict = dict(cursor.fetchall())
        logger.info("Account lookup dictionary created.")

        # Step 3: Map foreign keys and bulk insert transactions
        logger.info("Mapping transaction foreign keys and inserting into transactions table...")
        
        tx_data = list(zip(
            df["step"].tolist(),
            [type_dict[t] for t in df["type"]],
            df["amount"].tolist(),
            [acc_dict[o] for o in df["nameOrig"]],
            df["oldbalanceOrg"].tolist(),
            df["newbalanceOrig"].tolist(),
            [acc_dict[d] for d in df["nameDest"]],
            df["oldbalanceDest"].tolist(),
            df["newbalanceDest"].tolist(),
            df["isFraud"].tolist(),
            df["isFlaggedFraud"].tolist()
        ))

        tx_insert_sql = """
        INSERT INTO transactions 
        (step, type_id, amount, name_orig_id, oldbalance_org, newbalance_orig, name_dest_id, oldbalance_dest, newbalance_dest, is_fraud, is_flagged_fraud)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """

        for i in range(0, len(tx_data), batch_size):
            cursor.executemany(tx_insert_sql, tx_data[i:i + batch_size])
            raw_conn.commit()
            if (i + batch_size) % 500000 == 0 or (i + batch_size) >= len(tx_data):
                logger.info(f"Inserted {min(i + batch_size, len(tx_data)):,}/{len(tx_data):,} transactions...")

        logger.info(f"ETL Load completed in {time.time() - start_time:.2f} seconds!")
        return True
    finally:
        cursor.close()
        raw_conn.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="High-Throughput ETL script for PaySim MySQL Ingestion.")
    parser.add_argument("--csv", type=str, default="data/raw/paysim.csv", help="Path to input PaySim CSV file")
    args = parser.parse_args()

    etl_load_data(csv_path=args.csv)
