"""真实 MySQL 隔离库验收：全局600条、稳定顺序、并发、完整问答和原最近5轮读取。"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sys
import time
import unittest
import uuid

import pymysql

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from base.config import Config
from storage.db.mysql_client import MySQLClient
from qa_system import IntegratedQASystem

EVIDENCE = {}


class StorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = Config()
        cls.production_db = cfg.MYSQL_DATABASE
        cls.test_db = "devdocs_storage_test_" + uuid.uuid4().hex[:12]
        cls.admin = pymysql.connect(host=cfg.MYSQL_HOST, user=cfg.MYSQL_USER,
                                    password=cfg.MYSQL_PASSWORD, database=cls.production_db)
        assert cls.test_db.startswith("devdocs_storage_test_") and cls.test_db != cls.production_db
        assert cls.production_db.replace("_", "").isalnum()
        with cls.admin.cursor() as cursor:
            cursor.execute(f"CREATE DATABASE `{cls.test_db}` CHARACTER SET utf8mb4")
            cursor.execute(f"CREATE TABLE `{cls.test_db}`.conversations LIKE `{cls.production_db}`.conversations")
        cfg.MYSQL_DATABASE = cls.test_db
        cls.storage = MySQLClient(cfg)
        cls.qa = IntegratedQASystem.__new__(IntegratedQASystem)
        cls.qa.mysql_client, cls.qa.logger = cls.storage, cls.storage.logger
        EVIDENCE["isolated_database"] = cls.test_db

    @classmethod
    def tearDownClass(cls):
        cls.storage.close()
        assert cls.test_db.startswith("devdocs_storage_test_") and cls.test_db != cls.production_db
        with cls.admin.cursor() as cursor:
            cursor.execute(f"DROP DATABASE `{cls.test_db}`")
        cls.admin.close()
        EVIDENCE["isolated_database_removed"] = True

    def setUp(self):
        with self.storage.connection.cursor() as cursor:
            cursor.execute("SELECT DATABASE()")
            self.assertEqual(self.test_db, cursor.fetchone()[0])
            cursor.execute("TRUNCATE TABLE conversations")
        self.storage.connection.commit()

    def seed(self, n, ties=False, mixed=False, session=None):
        rows = [(i, session or f"seed_{i%7}", f"q{i}", f"a{i}",
                 datetime(2020, 1, 1)+timedelta(seconds=0 if ties else (i*19)%67 if mixed else i))
                for i in range(1, n+1)]
        with self.storage.connection.cursor() as cursor:
            cursor.executemany("INSERT INTO conversations (id,session_id,question,answer,timestamp) "
                               "VALUES (%s,%s,%s,%s,%s)", rows)
        self.storage.connection.commit()
        return rows

    def rows(self):
        self.storage.connection.commit()
        with self.storage.connection.cursor() as cursor:
            cursor.execute("SELECT id,session_id,question,answer,timestamp FROM conversations ORDER BY id")
            return cursor.fetchall()

    def test_overflow_keeps_newest_complete_pairs_across_sessions(self):
        seeded = self.seed(610, mixed=True)
        self.storage.save_conversation("latest", "q611", "a611")
        rows = self.rows()
        expected = {r[0] for r in sorted(seeded, key=lambda r: (r[4], r[0]))[-599:]} | {611}
        self.assertEqual(600, len(rows))
        self.assertEqual(expected, {r[0] for r in rows})
        self.assertTrue(all(r[3] == "a"+r[2][1:] for r in rows))
        EVIDENCE["overflow"] = {"seeded": 610, "after_append": len(rows),
                                "exact_time_id_survivors": True, "complete_pairs": True,
                                "sessions": len({r[1] for r in rows})}

    def test_equal_timestamps_use_stable_ids(self):
        self.seed(610, ties=True)
        self.storage.save_conversation("latest", "q611", "a611")
        self.assertEqual(set(range(12, 612)), {r[0] for r in self.rows()})
        EVIDENCE["timestamp_ties"] = {"kept_ids": "12..611", "count": 600}

    def test_concurrent_writers_never_commit_more_than_600(self):
        self.seed(590)
        observer = self.storage._connect()
        observer.autocommit(True)
        counts = []
        try:
            with ThreadPoolExecutor(max_workers=12) as pool:
                futures = [pool.submit(self.storage.save_conversation, f"worker_{i%4}",
                                       f"concurrent_{i}", f"answer_{i}") for i in range(50)]
                while not all(f.done() for f in futures):
                    with observer.cursor() as cursor:
                        cursor.execute("SELECT COUNT(*) FROM conversations")
                        counts.append(cursor.fetchone()[0])
                    time.sleep(0.01)
                for f in futures:
                    f.result()
        finally:
            observer.close()
        rows = self.rows()
        self.assertEqual(600, len(rows))
        self.assertTrue(all(c <= 600 for c in counts))
        expected = {(f"worker_{i%4}", f"concurrent_{i}", f"answer_{i}") for i in range(50)}
        self.assertEqual(expected, {(r[1], r[2], r[3]) for r in rows if r[2].startswith("concurrent_")})
        EVIDENCE["concurrency"] = {"workers": 12, "writes": 50, "seeded": 590,
                                  "final_count": len(rows), "observed_max": max(counts+[len(rows)]),
                                  "all_50_new_pairs_in_correct_sessions": True}

    def test_no_per_session_limit_and_original_last_five_reader(self):
        self.seed(16, session="single_session")
        history = self.qa.update_session_history("single_session", "q17", "a17")
        self.assertEqual(17, len(self.rows()))
        self.assertEqual([f"q{i}" for i in range(13, 18)], [h["question"] for h in history])
        self.assertEqual(history, self.qa.get_session_history("single_session"))
        self.assertEqual([], self.qa.get_session_history("different_session"))
        EVIDENCE["context"] = {"stored_in_one_session": 17, "read_rounds": len(history),
                               "questions": [h["question"] for h in history], "other_session_empty": True}

    def test_failed_insert_rolls_back_and_releases_lock(self):
        self.seed(1)
        before = self.rows()
        with self.assertRaises(pymysql.IntegrityError):
            self.storage.save_conversation("invalid", "question", None)
        self.assertEqual(before, self.rows())
        self.storage.save_conversation("valid", "q2", "a2")
        self.assertEqual(2, len(self.rows()))
        EVIDENCE["rollback"] = {"original_pair_unchanged": True, "next_writer_succeeded": True}


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(StorageTests))
    EVIDENCE.update(total=result.testsRun, failures=len(result.failures), errors=len(result.errors))
    output = Path(os.environ.get("RAG_RESULT_OUT", ROOT / "eval/results/session_storage_mysql_20261122.json"))
    with output.open("x", encoding="utf-8") as f:
        json.dump(EVIDENCE, f, ensure_ascii=False, indent=2)
    sys.exit(0 if result.wasSuccessful() else 1)
