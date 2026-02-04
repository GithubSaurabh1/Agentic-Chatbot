"""
PostgreSQL database connection and setup with pgvector extension.

This file handles:
1. Database connection management
2. Schema initialization (tables, indexes)
3. Conversation/message operations
4. pgvector setup for embeddings (RAG)

Prerequisites:
- PostgreSQL 14+
- pgvector extension installed
- Database created: createdb rag_chatbot
"""

import psycopg2
from psycopg2.extras import Json, RealDictCursor
from psycopg2.pool import ThreadedConnectionPool
from contextlib import contextmanager
import sys
import os

# Add project root to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.config import settings


# ═══════════════════════════════════════════════════════════════════
# CONNECTION MANAGEMENT
# ═══════════════════════════════════════════════════════════════════

# Global connection pool
_pool = None

def get_pool():
    """Get or create the connection pool."""
    global _pool
    if _pool is None:
        print("[DB] Initializing connection pool...")
        _pool = ThreadedConnectionPool(
            minconn=1,
            maxconn=settings.MAX_DB_CONNECTIONS if hasattr(settings, 'MAX_DB_CONNECTIONS') else 20,
            dsn=settings.DATABASE_URL
        )
    return _pool

@contextmanager
def get_db():
    """
    Context manager for database connections using a pool.
    """
    pool = get_pool()
    conn = pool.getconn()
    try:
        yield conn
    finally:
        pool.putconn(conn)


# ═══════════════════════════════════════════════════════════════════
# DATABASE INITIALIZATION
# ═══════════════════════════════════════════════════════════════════

def init_db():
    """
    Initialize database schema and pgvector extension.
    Run ONCE during setup.
    """

    print("[DB] Initializing database...")

    with get_db() as conn:
        with conn.cursor() as cur:

            # ───────────────────────────────────────────
            # 1. Enable pgvector
            # ───────────────────────────────────────────
            print("[DB] Enabling pgvector extension...")
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            # ───────────────────────────────────────────
            # 2. Conversations table
            # ───────────────────────────────────────────
            print("[DB] Creating conversations table...")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    title TEXT NOT NULL DEFAULT 'New Conversation',
                    pinned BOOLEAN DEFAULT FALSE,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    updated_at TIMESTAMPTZ DEFAULT NOW()
                );
            """)

            # ───────────────────────────────────────────
            # 3. Messages table
            # ───────────────────────────────────────────
            print("[DB] Creating messages table...")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    conversation_id UUID REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT CHECK (role IN ('user', 'assistant', 'system')),
                    content TEXT NOT NULL,
                    metadata JSONB DEFAULT '{}'::jsonb,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
            """)

            # ───────────────────────────────────────────
            # 4. DOCUMENT CHUNKS (THREAD-SCOPED RAG)
            # ───────────────────────────────────────────
            print("[DB] Creating document_chunks table (thread-scoped)...")
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

                    -- 🔒 Thread isolation (MANDATORY)
                    thread_id TEXT NOT NULL,

                    -- 📄 Document identity
                    document_name TEXT NOT NULL,
                    file_path TEXT,

                    -- 🧠 Chunk content
                    chunk_text TEXT NOT NULL,

                    -- 🔢 Vector embedding (nomic-embed-text-v1.5)
                    embedding VECTOR({settings.EMBEDDING_DIMENSION}) NOT NULL,

                    -- 🧾 Metadata
                    metadata JSONB DEFAULT '{{}}'::jsonb,

                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
            """)

            # ───────────────────────────────────────────
            # 5. Indexes
            # ───────────────────────────────────────────
            print("[DB] Creating indexes...")

            # Thread isolation
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_document_chunks_thread
                ON document_chunks(thread_id);
            """)

            # Vector similarity (cosine)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding
                ON document_chunks
                USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100);
            """)

            # Document lookup
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_document_chunks_name
                ON document_chunks(document_name);
            """)

            # Messages lookup
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, created_at);
            """)

            # Pinned conversations
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_conversations_pinned
                ON conversations(pinned, updated_at DESC);
            """)

            conn.commit()

        print("[DB] + Database initialized successfully")


# ═══════════════════════════════════════════════════════════════════
# DEVELOPMENT UTILITIES
# ═══════════════════════════════════════════════════════════════════

def drop_all_tables():
    """
    ⚠️ DEV ONLY — Drops all tables.
    """
    print("[DB] WARNING: Dropping all tables...")

    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS messages CASCADE;")
            cur.execute("DROP TABLE IF EXISTS conversations CASCADE;")
            cur.execute("DROP TABLE IF EXISTS document_chunks CASCADE;")
            conn.commit()

    print("[DB] ✓ All tables dropped")


# ═══════════════════════════════════════════════════════════════════
# CONVERSATION MANAGEMENT (UNCHANGED)
# ═══════════════════════════════════════════════════════════════════

def create_conversation(title: str = "New Conversation") -> str:
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO conversations (title) VALUES (%s) RETURNING id",
                (title,)
            )
            cid = cur.fetchone()[0]
            conn.commit()
    return str(cid)


def get_conversation_messages(conversation_id: str):
    with get_db() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT id, role, content, metadata, created_at
                FROM messages
                WHERE conversation_id = %s
                ORDER BY created_at ASC
            """, (conversation_id,))
            return cur.fetchall()


def save_message(conversation_id: str, role: str, content: str, metadata: dict | None = None):
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO messages (conversation_id, role, content, metadata)
                VALUES (%s, %s, %s, %s)
            """, (conversation_id, role, content, Json(metadata or {})))

            cur.execute("""
                UPDATE conversations
                SET updated_at = NOW()
                WHERE id = %s
            """, (conversation_id,))
            conn.commit()


def get_all_conversations():
    with get_db() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT id, title, pinned, created_at, updated_at
                FROM conversations
                ORDER BY
                    CASE WHEN pinned THEN 0 ELSE 1 END,
                    updated_at DESC
            """)
            return cur.fetchall()


def update_conversation_title(conversation_id: str, title: str):
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE conversations SET title = %s WHERE id = %s",
                (title, conversation_id)
            )
            conn.commit()


def toggle_conversation_pin(conversation_id: str) -> bool:
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE conversations
                SET pinned = NOT pinned
                WHERE id = %s
                RETURNING pinned
            """, (conversation_id,))
            pinned = cur.fetchone()[0]
            conn.commit()
    return pinned


def delete_conversation(conversation_id: str):
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM conversations WHERE id = %s", (conversation_id,))
            conn.commit()


# ═══════════════════════════════════════════════════════════════════
# CLI ENTRY
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("DATABASE SETUP")
    print("=" * 60)

    try:
        with get_db():
            print("✓ Database connection successful")
    except Exception as e:
        print(f"✗ Connection failed: {e}")
        exit(1)

    init_db()
    print("\n✓ Database ready!")



