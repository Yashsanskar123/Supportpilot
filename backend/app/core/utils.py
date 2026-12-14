def like_pattern(term: str) -> str:
    """Builds a case-insensitive 'contains' pattern, escaping LIKE wildcards (use with escape='\\')."""
    escaped = term.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"
