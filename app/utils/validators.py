import re

# Grouping must be one of 10, 5-5, 3-3-4 or 4-3-3, so that unrelated table numbers are not glued.
_SEP = r"[ \-]"
MOBILE_RE = re.compile(
    rf"""(?<![\w+])(?<!\d[.,/\-])
    (?:(?:\+|00)?91[\s\-.)]{{0,3}}|0[\s\-]?)?
    (?P<number>
        [6-9]\d{{9}}
      | [6-9]\d{{4}}{_SEP}\d{{5}}
      | [6-9]\d{{2}}{_SEP}\d{{3}}{_SEP}\d{{4}}
      | [6-9]\d{{3}}{_SEP}\d{{3}}{_SEP}\d{{3}}
    )
    (?![\w])(?![.,/]\d)""",
    re.VERBOSE,
)
EMAIL_RE = re.compile(r"(?<![\w.+-])[A-Za-z0-9][A-Za-z0-9._%+-]{0,63}@"
                      r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,24}(?![\w-])")

# Text immediately before a number that shows it is not a phone number.
NOT_A_PHONE_RE = re.compile(
    r"(a/c|account|acct|gstin|\bcin\b|\bpan\b|\budyam|survey|s\.\s?f\.?\s?no|invoice|receipt|"
    r"challan|transaction|\butr\b|consumer no|service no|application no|\bfax\b|\brs\b\.?|₹|"
    r"hs code)[\s:.#\-]*(no\.?|number)?[\s:.#\-]*$",
    re.I,
)


PHONE_HINT_RE = re.compile(r"(mobile|phone|contact|\bph\b|\bcell\b|\bmob\b|\btel\b|\bct\b|whatsapp|\+91)", re.I)


def is_table_figures(raw: str, before: str) -> bool:
    """'898 500 1398' is usually three table figures; accept that spacing only with a phone label."""
    spaced_in_three = re.fullmatch(r"\d{3,4} \d{3} \d{3,4}", raw.strip())
    return bool(spaced_in_three) and not PHONE_HINT_RE.search(before)


def normalise_mobile(raw: str) -> str | None:
    """Return +91XXXXXXXXXX for a plausible Indian mobile number, else None."""
    digits = re.sub(r"\D", "", raw)
    if len(digits) > 10:
        for prefix in ("0091", "91", "0"):
            if digits.startswith(prefix) and len(digits) - len(prefix) == 10:
                digits = digits[len(prefix):]
                break
    if len(digits) != 10 or digits[0] not in "6789" or len(set(digits)) == 1:
        return None
    if digits in {"9876543210", "6789012345", "9999999990"}:
        return None  # well-known dummy numbers
    return "+91" + digits


def normalise_email(raw: str) -> str | None:
    value = raw.strip().strip(".").lower()
    if ".." in value or value.endswith((".png", ".jpg", ".pdf")):
        return None
    return value if EMAIL_RE.fullmatch(value) else None


def matches_masked(number: str, masked: str | None) -> bool:
    """True if a full number agrees with the visible digits of a masked one (xxxxxx6498)."""
    if not masked:
        return False
    visible = re.search(r"\d{4,}$", masked.strip())
    return bool(visible) and re.sub(r"\D", "", number).endswith(visible.group())
