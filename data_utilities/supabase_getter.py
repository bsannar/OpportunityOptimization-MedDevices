from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from supabase import Client, create_client


load_dotenv()


def create_supabase_client() -> Client:
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY")

    if not supabase_url:
        raise RuntimeError("Missing SUPABASE_URL in environment or .env file.")

    if not supabase_key:
        raise RuntimeError("Missing SUPABASE_KEY in environment or .env file.")

    return create_client(supabase_url, supabase_key)


def get_row_by_id(
    table_name: str,
    row_id: int,
    selected_columns: str = "*",
) -> dict[str, Any] | None:
    supabase = create_supabase_client()

    response = (
        supabase
        .table(table_name)
        .select(selected_columns)
        .eq("id", row_id)
        .limit(1)
        .execute()
    )

    if not response.data:
        return None

    return response.data[0]