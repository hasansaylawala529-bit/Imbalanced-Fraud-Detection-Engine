-- Imbalanced Fraud Detection Engine - Normalized 3NF MySQL Schema
-- Database schema designed for high-throughput transaction indexing and relational integrity

CREATE DATABASE IF NOT EXISTS fraud_detection_db;
USE fraud_detection_db;

-- 1. Lookup table for Transaction Types
DROP TABLE IF EXISTS transactions;
DROP TABLE IF EXISTS accounts;
DROP TABLE IF EXISTS transaction_types;

CREATE TABLE transaction_types (
    type_id INT AUTO_INCREMENT PRIMARY KEY,
    type_name VARCHAR(20) NOT NULL UNIQUE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 2. Entities table for Accounts (Origin and Destination)
CREATE TABLE accounts (
    account_id INT AUTO_INCREMENT PRIMARY KEY,
    account_number VARCHAR(50) NOT NULL UNIQUE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 3. Core Transactions Fact Table (3NF with FK References)
CREATE TABLE transactions (
    transaction_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    step INT NOT NULL COMMENT '1 step equals 1 hour of simulated time',
    type_id INT NOT NULL,
    amount DECIMAL(18, 2) NOT NULL,
    name_orig_id INT NOT NULL,
    oldbalance_org DECIMAL(18, 2) NOT NULL,
    newbalance_orig DECIMAL(18, 2) NOT NULL,
    name_dest_id INT NOT NULL,
    oldbalance_dest DECIMAL(18, 2) NOT NULL,
    newbalance_dest DECIMAL(18, 2) NOT NULL,
    is_fraud TINYINT(1) NOT NULL DEFAULT 0 COMMENT 'Target label: 1=Fraud, 0=Legitimate',
    is_flagged_fraud TINYINT(1) NOT NULL DEFAULT 0 COMMENT 'Business rule flag: >200,000 in single step',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    FOREIGN KEY (type_id) REFERENCES transaction_types(type_id) ON DELETE RESTRICT ON UPDATE CASCADE,
    FOREIGN KEY (name_orig_id) REFERENCES accounts(account_id) ON DELETE RESTRICT ON UPDATE CASCADE,
    FOREIGN KEY (name_dest_id) REFERENCES accounts(account_id) ON DELETE RESTRICT ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Indexes for performance tuning on temporal queries and aggregation lookups
CREATE INDEX idx_transactions_step ON transactions(step);
CREATE INDEX idx_transactions_orig ON transactions(name_orig_id);
CREATE INDEX idx_transactions_dest ON transactions(name_dest_id);
CREATE INDEX idx_transactions_fraud ON transactions(is_fraud);
CREATE INDEX idx_transactions_type_fraud ON transactions(type_id, is_fraud);
