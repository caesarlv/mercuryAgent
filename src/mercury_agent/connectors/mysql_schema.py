"""连接器目录、审计与密文表。仅密文列使用二进制存储。"""

CATALOG = """
CREATE TABLE IF NOT EXISTS connector_app_keys (
    delivery VARCHAR(24) NOT NULL,
    server VARCHAR(128) PRIMARY KEY, revision VARCHAR(64) NOT NULL, payload LONGBLOB NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;
CREATE TABLE IF NOT EXISTS connector_endpoints (
    server VARCHAR(128) PRIMARY KEY, url VARCHAR(1024) NOT NULL, bearer TINYINT NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;
CREATE TABLE IF NOT EXISTS connector_catalog (
    server VARCHAR(128) PRIMARY KEY, source_id VARCHAR(64), payload LONGTEXT,
    last_sync VARCHAR(40), last_error TEXT
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;
CREATE TABLE IF NOT EXISTS connector_grants (
    server VARCHAR(128) NOT NULL, user_id VARCHAR(128) NOT NULL, source_id VARCHAR(64),
    enabled TINYINT, PRIMARY KEY(server,user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;
CREATE TABLE IF NOT EXISTS connector_calls (
    id BIGINT AUTO_INCREMENT PRIMARY KEY, created_at VARCHAR(40), request_id TEXT,
    user_id VARCHAR(128), server VARCHAR(128), tool TEXT, status VARCHAR(128), elapsed_ms BIGINT,
    INDEX connector_by_user(user_id,id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;
"""

CREDENTIALS = """
CREATE TABLE IF NOT EXISTS connector_credentials (
    server VARCHAR(128) NOT NULL, user_id VARCHAR(128) NOT NULL, revision VARCHAR(64) NOT NULL,
    payload LONGBLOB NOT NULL, PRIMARY KEY(server,user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;
CREATE TABLE IF NOT EXISTS connector_oauth_states (
    server VARCHAR(128) NOT NULL, user_id VARCHAR(128) NOT NULL,
    digest VARCHAR(64) NOT NULL UNIQUE, payload LONGBLOB NOT NULL, expires_at BIGINT NOT NULL,
    used TINYINT NOT NULL DEFAULT 0, PRIMARY KEY(server,user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;
"""
