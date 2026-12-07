
import sqlite3

DATABASE = "mailguard.db"


def get_connection():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():

    connection = get_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS email_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email_text TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()
    connection.close()


def save_prediction(email_text, prediction, confidence):

    connection = get_connection()

    connection.execute("""
        INSERT INTO email_history
        (email_text, prediction, confidence)
        VALUES (?, ?, ?)
    """, (email_text, prediction, confidence))

    connection.commit()
    connection.close()


def get_statistics():

    connection = get_connection()

    total = connection.execute(
        "SELECT COUNT(*) FROM email_history"
    ).fetchone()[0]

    spam = connection.execute(
        "SELECT COUNT(*) FROM email_history WHERE prediction = 'SPAM'"
    ).fetchone()[0]

    not_spam = connection.execute(
        "SELECT COUNT(*) FROM email_history WHERE prediction = 'NOT SPAM'"
    ).fetchone()[0]

    connection.close()

    return {
        "total": total,
        "spam": spam,
        "not_spam": not_spam
    }


def get_recent_history(limit=5):

    connection = get_connection()

    history = connection.execute("""
        SELECT id, email_text, prediction, confidence, created_at
        FROM email_history
        ORDER BY id DESC
        LIMIT ?
    """, (limit,)).fetchall()

    connection.close()

    return [dict(row) for row in history]
