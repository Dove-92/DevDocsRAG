import os
import sys
import hashlib

import pymysql

_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(os.path.dirname(_current_dir))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from base import logger, Config


class MySQLClient:
    def __init__(self, config=None):
        self.logger = logger
        self.config = config or Config()
        try:
            self.connection = self._connect()
            self.cursor = self.connection.cursor()
            self.logger.info('MysQL 连接成功')
        except pymysql.MySQLError as e:
            self.logger.error(f'MysQL 连接失败:{e}')
            raise

    def _connect(self):
        return pymysql.connect(host=self.config.MYSQL_HOST, user=self.config.MYSQL_USER,
                               password=self.config.MYSQL_PASSWORD, database=self.config.MYSQL_DATABASE)

    def save_conversation(self, session_id, question, answer):
        """独立连接持有跨进程锁，将完整问答写入及全局保留 600 条原子提交。"""
        lock_name = "devdocsrag:conversations:" + hashlib.sha256(
            self.config.MYSQL_DATABASE.encode()).hexdigest()[:24]
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT GET_LOCK(%s, 10)", (lock_name,))
                if cursor.fetchone()[0] != 1:
                    raise TimeoutError("获取聊天记录写入锁超时")
                try:
                    connection.begin()
                    cursor.execute("""
                        INSERT INTO conversations (session_id, question, answer, timestamp)
                        VALUES (%s, %s, %s, NOW())
                    """, (session_id, question, answer))
                    cursor.execute("""
                        DELETE FROM conversations WHERE id NOT IN (
                            SELECT id FROM (
                                SELECT id FROM conversations
                                ORDER BY timestamp DESC, id DESC LIMIT 600
                            ) AS newest
                        )
                    """)
                    connection.commit()
                except Exception:
                    connection.rollback()
                    raise
                finally:
                    cursor.execute("SELECT RELEASE_LOCK(%s)", (lock_name,))

    def close(self):
        try:
            self.cursor.close()
            self.connection.close()
            self.logger.info("MysQL 连接已关闭")
        except pymysql.MySQLError as e:
            self.logger.error(f"关闭连接失败:{e}")
