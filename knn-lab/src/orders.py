"""Đơn demo lưu cục bộ. Chỉ MATCH được chuyển sang ly tiếp theo."""

import json
import sqlite3
from contextlib import closing

from flask import jsonify, render_template, request


def decision(result, expected):
    if result["status"] != "OK":
        return "REVIEW"
    return "MATCH" if result["predicted"] == expected else "MISMATCH"


def register_orders(app, database, names, classify, checkpoint):
    database.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(database)) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY, items TEXT NOT NULL, completed INTEGER DEFAULT 0,
                ready INTEGER DEFAULT 0, created TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY, order_id INTEGER, cup INTEGER, expected TEXT,
                decision TEXT, prediction TEXT, checkpoint TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP
            );
        """)

    @app.get("/orders")
    def counter():
        return render_template("orders.html", names=names)

    @app.get("/api/orders")
    def list_orders():
        with closing(sqlite3.connect(database)) as db:
            db.row_factory = sqlite3.Row
            orders = db.execute("""
                SELECT * FROM orders WHERE ready=0 OR id IN
                (SELECT id FROM orders WHERE ready=1 ORDER BY id DESC LIMIT 10)
                ORDER BY ready, id DESC
            """)
            attempts = db.execute("SELECT * FROM attempts ORDER BY id DESC LIMIT 20")
            return jsonify(
                orders=[{**r, "items": json.loads(r["items"])} for r in orders],
                attempts=[{**r, "prediction": json.loads(r["prediction"])} for r in attempts],
            )

    @app.post("/api/orders")
    def create_order():
        payload = request.get_json(silent=True)
        items = payload.get("items") if isinstance(payload, dict) else None
        if not (isinstance(items, list) and 1 <= len(items) <= 20
                and all(isinstance(item, str) and item in names for item in items)):
            return jsonify(error="Chọn từ 1 đến 20 ly thuộc ba món hỗ trợ."), 400
        with closing(sqlite3.connect(database)) as db, db:
            order_id = db.execute("INSERT INTO orders(items) VALUES (?)",
                                  (json.dumps(items),)).lastrowid
        return jsonify(id=order_id), 201

    @app.post("/api/orders/<int:order_id>/cups/<int:cup>")
    def check_cup(order_id, cup):
        with closing(sqlite3.connect(database)) as db, db:
            row = db.execute("SELECT items, completed FROM orders WHERE id=?", (order_id,)).fetchone()
            if row is None:
                return jsonify(error="Không tìm thấy đơn."), 404
            items, completed = json.loads(row[0]), row[1]
            if cup != completed + 1 or cup > len(items):
                return jsonify(error="Ly này không còn chờ kiểm tra. Hãy tải lại đơn."), 409
            expected = items[completed]
            result = classify()
            verdict = decision(result, expected)
            count = completed + int(verdict == "MATCH")
            ready = count == len(items)
            # Kiểm tra lại nếu máy khác vừa duyệt trong khi chạy KNN.
            updated = db.execute("""
                UPDATE orders SET completed=?, ready=? WHERE id=? AND completed=? AND ready=0
            """, (count, ready, order_id, completed))
            if updated.rowcount != 1:
                return jsonify(error="Đơn vừa được cập nhật trên thiết bị khác."), 409
            db.execute("""
                INSERT INTO attempts(order_id,cup,expected,decision,prediction,checkpoint)
                VALUES (?,?,?,?,?,?)
            """, (order_id, cup, expected, verdict, json.dumps(result), checkpoint))
        return jsonify(**result, expected=expected, decision=verdict, ready=ready, completed=count)
