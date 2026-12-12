"""Input validation shared by query transformation strategies."""


def validate_query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    return query
