"""隔离前端验收入口：原 HTML/原只读API函数 + 12 个合成MySQL会话，无RAG调用。"""
import ast
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
import pymysql
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from base.config import Config
from storage.db.mysql_client import MySQLClient
from qa_system import IntegratedQASystem

cfg = Config()
production_db = cfg.MYSQL_DATABASE
test_db = "devdocs_frontend_test_" + uuid.uuid4().hex[:12]
assert production_db.replace("_", "").isalnum()
admin = pymysql.connect(host=cfg.MYSQL_HOST, user=cfg.MYSQL_USER,
                        password=cfg.MYSQL_PASSWORD, database=production_db)
with admin.cursor() as cursor:
    cursor.execute(f"CREATE DATABASE `{test_db}` CHARACTER SET utf8mb4")
    cursor.execute(f"CREATE TABLE `{test_db}`.conversations LIKE `{production_db}`.conversations")
cfg.MYSQL_DATABASE = test_db
storage = MySQLClient(cfg)
with storage.connection.cursor() as cursor:
    cursor.executemany("INSERT INTO conversations (session_id,question,answer,timestamp) VALUES (%s,%s,%s,%s)",
        [(f"{i:08d}-1111-4111-8111-111111111111", f"隔离会话{i}的测试问题", f"隔离会话{i}的测试回答",
          datetime(2020, 1, 1)+timedelta(seconds=i)) for i in range(1, 13)])
storage.connection.commit()
qa = IntegratedQASystem.__new__(IntegratedQASystem)
qa.mysql_client, qa.logger, qa.config = storage, storage.logger, cfg
app = FastAPI()
calls = {"create": 0, "delete": 0}

# 直接使用生产路由函数；不运行 app.py 中无关的全局RAG模型初始化。
tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
functions = [n for n in tree.body if isinstance(n, ast.AsyncFunctionDef)
             and n.name in {"read_root", "create_session", "list_sessions", "get_history", "get_sources"}]
exec(compile(ast.Module(body=functions, type_ignores=[]), str(ROOT / "app.py"), "exec"),
     {"app": app, "qa_system": qa, "uuid": uuid, "FileResponse": FileResponse, "HTTPException": HTTPException})


def snapshot():
    storage.connection.commit()
    with storage.connection.cursor() as cursor:
        cursor.execute("SELECT id,session_id,question,answer,timestamp FROM conversations ORDER BY id")
        rows = cursor.fetchall()
    return {"rows": len(rows), "sha256": hashlib.sha256(json.dumps(rows, default=str).encode()).hexdigest()}


initial = snapshot()


@app.middleware("http")
async def count_requests(request, call_next):
    if request.url.path == "/api/create_session" and request.method == "POST":
        calls["create"] += 1
    if request.method == "DELETE":
        calls["delete"] += 1
    return await call_next(request)


@app.get("/_test/state")
async def state():
    return {"database": test_db, "initial": initial, "current": snapshot(), "calls": calls}


@app.on_event("shutdown")
async def cleanup():
    final = {"database": test_db, "initial": initial, "final": snapshot(), "calls": calls}
    storage.close()
    assert test_db.startswith("devdocs_frontend_test_") and test_db != production_db
    with admin.cursor() as cursor:
        cursor.execute(f"DROP DATABASE `{test_db}`")
    admin.close()
    final["isolated_database_removed"] = True
    output = Path(os.environ.get("RAG_RESULT_OUT", ROOT / "eval/results/session_management_frontend_fixture_20261122.json"))
    with output.open("x", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8082)
