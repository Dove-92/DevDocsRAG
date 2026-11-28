"""真实 HTTP/MySQL 会话索引回归；不调用 LLM，不删除已有会话。"""
import hashlib
import json
from pathlib import Path
import sys
import unittest

import pymysql
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from base.config import Config

BASE = "http://127.0.0.1:8081"


def db_snapshot():
    cfg = Config()
    with pymysql.connect(host=cfg.MYSQL_HOST, user=cfg.MYSQL_USER,
                         password=cfg.MYSQL_PASSWORD, database=cfg.MYSQL_DATABASE) as db:
        with db.cursor() as cursor:
            cursor.execute("SELECT id,session_id,question,answer,timestamp FROM conversations ORDER BY id")
            return cursor.fetchall()


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, default=str).encode()).hexdigest()


class SessionListTests(unittest.TestCase):
    def test_list_includes_all_saved_sessions_and_counts(self):
        rows = db_snapshot()
        expected = {}
        for row in rows:
            expected[row[1]] = expected.get(row[1], 0) + 1
        response = requests.get(BASE + "/api/sessions", timeout=10)
        self.assertEqual(200, response.status_code)
        actual = response.json()["sessions"]
        self.assertTrue({s["session_id"]: s["rounds"] for s in actual} == expected,
                        "会话列表必须包含数据库全部已保存会话及正确轮数")

    def test_create_preserves_old_sessions_and_history(self):
        before = db_snapshot()
        first = requests.post(BASE + "/api/create_session", timeout=10).json()["session_id"]
        second = requests.post(BASE + "/api/create_session", timeout=10).json()["session_id"]
        self.assertNotEqual(first, second)
        saved = requests.get(BASE + "/api/sessions", timeout=10).json()["sessions"]
        self.assertTrue({row[1] for row in before}.issubset({s["session_id"] for s in saved}))
        if before:
            sid = before[0][1]
            history = requests.get(BASE + "/api/history/" + sid, timeout=10).json()["history"]
            existing_pairs = {(row[2], row[3]) for row in before if row[1] == sid}
            self.assertTrue(history and all((h["question"], h["answer"]) in existing_pairs for h in history),
                            "旧会话历史必须仍属于原 session_id")
        self.assertEqual(fingerprint(before), fingerprint(db_snapshot()), "创建会话不得修改已有问答")


if __name__ == "__main__":
    unittest.main()
