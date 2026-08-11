"""
Data Ingestion & Preprocessing Module for PaySim Financial Fraud Detection.

Supports reading from:
1. Normalized 3NF MySQL database via chunked SQL JOIN query across transactions, accounts, and transaction_types.
2. Raw CSV file as fallback.
"""

import os
import logging
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_data_from_mysql(chunk_size=500000):
    """
    Query and reconstruct flat PaySim DataFrame directly from normalized 3NF MySQL database.
    Executes relational JOIN across transactions, transaction_types, and origin/destination accounts.
    Uses chunked reading for low-memory, fast ingestion.
    """
    load_dotenv()
    db_user = os.getenv("DB_USER", "root")
    db_pass = os.getenv("DB_PASSWORD", "")
    db_host = os.getenv("DB_HOST", "localhost")
    db_port = int(os.getenv("DB_PORT", "3306"))
    db_name = os.getenv("DB_NAME", "fraud_detection_db")

    url_obj = URL.create(
        drivername="mysql+mysqlconnector",
        username=db_user,
        password=db_pass,
        host=db_host,
        port=db_port,
        database=db_name
    )
    logger.info(f"Connecting to MySQL database '{db_name}' at {db_host}:{db_port}...")
    engine = create_engine(url_obj)

    query = """
    SELECT 
        t.step,
        tt.type_name AS type,
        t.amount,
        orig.account_number AS nameOrig,
        t.oldbalance_org AS oldbalanceOrg,
        t.newbalance_orig AS newbalanceOrig,
        dest.account_number AS nameDest,
        t.oldbalance_dest AS oldbalanceDest,
        t.newbalance_dest AS newbalanceDest,
        t.is_fraud AS isFraud,
        t.is_flagged_fraud AS isFlaggedFraud
    FROM transactions t
    JOIN transaction_types tt ON t.type_id = tt.type_id
    JOIN accounts orig ON t.name_orig_id = orig.account_id
    JOIN accounts dest ON t.name_dest_id = dest.account_id
    ORDER BY t.step;
    """

    logger.info("Executing chunked MySQL JOIN query...")
    chunks = []
    for chunk in pd.read_sql_query(query, con=engine, chunksize=chunk_size):
        chunks.append(chunk)
        logger.info(f"Retrieved {sum(len(c) for c in chunks):,} records from MySQL...")

    df = pd.concat(chunks, ignore_index=True)
    logger.info(f"Successfully loaded {len(df):,} records directly from MySQL database.")
    return df


def load_raw_data(file_path="data/raw/paysim.csv", use_db=False):
    """
    Load PaySim dataset from MySQL database or raw CSV file.
    """
    if use_db:
        return load_data_from_mysql()

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Raw data file not found at '{file_path}'. Please place Kaggle dataset there or use MySQL DB mode.")

    logger.info(f"Loading dataset from CSV file at {file_path}...")
    df = pd.read_csv(file_path)
    logger.info(f"Loaded dataset with shape: {df.shape}")
    return df


def clean_data(df):
    """
    Clean dataset: handle missing values and target types.
    """
    logger.info("Cleaning dataset...")
    df = df.copy()

    num_cols = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
    df[num_cols] = df[num_cols].fillna(0.0)
    
    df["isFraud"] = df["isFraud"].astype(int)
    df["isFlaggedFraud"] = df["isFlaggedFraud"].astype(int)

    logger.info("Data cleaning completed successfully.")
    return df


def stratified_split(df, test_size=0.2, random_state=42):
    """
    Split dataset into train and test sets with stratification on 'isFraud'.
    """
    logger.info(f"Performing stratified train/test split (test_size={test_size})...")
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["isFraud"],
        random_state=random_state
    )

    logger.info(f"Train set shape: {train_df.shape} | Fraud ratio: {train_df['isFraud'].mean():.4%}")
    logger.info(f"Test set shape: {test_df.shape} | Fraud ratio: {test_df['isFraud'].mean():.4%}")
    
    return train_df, test_df


def run_preprocess_pipeline(input_path="data/raw/paysim.csv", use_db=False, test_size=0.2, random_state=42):
    """
    End-to-end preprocessing pipeline wrapper.
    """
    raw_df = load_raw_data(file_path=input_path, use_db=use_db)
    cleaned_df = clean_data(raw_df)
    train_df, test_df = stratified_split(cleaned_df, test_size=test_size, random_state=random_state)
    return train_df, test_df


if __name__ == "__main__":
    sample_path = "data/raw/paysim.csv"
    if os.path.exists(sample_path):
        train, test = run_preprocess_pipeline(sample_path)
    else:
        print(f"Please place your PaySim CSV file at '{sample_path}' before running.")
