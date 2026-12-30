import re

HONORIFICS = r"(?:Mr|Mrs|Ms|Dr|Thiru|Tmt|Selvi|Shri|Smt|Er)"


def clean(value: str | None) -> str | None:
    """Collapse whitespace; turn portal placeholders into None."""
    if value is None:
        return None
    value = re.sub(r"\s+", " ", value).strip()
    return None if value.upper() in {"", "NA", "N/A", "-"} else value


def name_tokens(name: str) -> list[str]:
    name = re.sub(rf"\b{HONORIFICS}\b\.?", " ", name, flags=re.I)
    return [t.lower() for t in re.findall(r"[A-Za-z]+", name)]


def company_tokens(name: str) -> list[str]:
    """Distinctive words of a company name (legal suffixes removed)."""
    generic = {"private", "limited", "pvt", "ltd", "llp", "company", "india", "the", "and",
               "industries", "infrastructure", "infrastructures", "projects", "developers"}
    return [t for t in re.findall(r"[a-z]+", name.lower()) if len(t) > 2 and t not in generic]
