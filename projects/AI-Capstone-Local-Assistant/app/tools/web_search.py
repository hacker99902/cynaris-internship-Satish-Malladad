
from ddgs import DDGS


def web_search(query: str, max_results: int = 5) -> list:
    """Search the web using meaningful query variations."""

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty")

    if not 1 <= max_results <= 10:
        raise ValueError("max_results must be between 1 and 10")

    original_query = query.strip()

    # Remove unnecessary leading words.
    cleaned_query = original_query
    cleaned_query = cleaned_query.removeprefix("the ")
    cleaned_query = cleaned_query.removeprefix("a ")
    cleaned_query = cleaned_query.removeprefix("an ")

    # Reorder the same keywords for another search attempt.
    words = cleaned_query.split()
    reordered_query = (
        " ".join(words[1:] + words[:1])
        if len(words) > 1
        else cleaned_query
    )

    queries = list(dict.fromkeys([
        original_query,
        cleaned_query,
        reordered_query,
    ]))

    for search_query in queries:
        try:
            with DDGS(timeout=20) as ddgs:
                results = ddgs.text(
                    search_query,
                    max_results=max_results
                )

            if results:
                return [
                    {
                        "title": item.get("title", ""),
                        "url": item.get("href", ""),
                        "snippet": item.get("body", "")
                    }
                    for item in results
                ]

        except Exception as error:
            print(
                f"Search attempt failed for "
                f"'{search_query}': {error}"
            )

    # Never return unrelated fallback results.
    return []
