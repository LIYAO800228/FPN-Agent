LAYERS = ("foundational", "developmental", "cutting_edge")


def extract_selected_ids(selected):
    """Read existing paper IDs without changing the selected evidence."""
    paper_ids = []
    seen = set()
    raw_count = 0
    for layer in LAYERS:
        for paper in selected.get(layer, []):
            paper_id = paper["id"]
            if not isinstance(paper_id, str) or not paper_id.strip():
                raise ValueError("Paper id must be a non-empty string.")
            paper_id = paper_id.strip()
            raw_count += 1
            if paper_id not in seen:
                seen.add(paper_id)
                paper_ids.append(paper_id)
    return {
        "paper_ids": paper_ids,
        "raw_count": raw_count,
        "duplicate_occurrences": raw_count - len(paper_ids),
    }
