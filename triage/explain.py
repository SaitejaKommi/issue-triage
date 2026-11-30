"""What to show beside a ranked file: why it is listed and which lines to look at."""
import math
from collections import Counter

from .bm25 import tokenize

LINE_CHARS, CONTEXT, SNIPPETS = 160, 1, 3
QUOTED_CHARS = 20  # a shorter line appearing in the issue is probably a coincidence
COMMENTS = ("//", "#", "*", "/*")


def rarity(contents: dict[str, Counter]) -> dict[str, float]:
    """Inverse document frequency of every token across the files."""
    frequency = Counter(token for counts in contents.values() for token in counts)
    return {token: math.log(1 + (len(contents) - n + 0.5) / (n + 0.5)) for token, n in frequency.items()}


def matching_lines(text: str, issue: str, weights: dict[str, float]) -> str:
    """Up to three short excerpts around the lines that say the most about the issue.

    Rare words count for more than common ones, comments count half, and code the issue quotes wins.
    """
    wanted = set(tokenize(issue))
    quoted = {line.strip() for line in issue.splitlines() if len(line.strip()) >= QUOTED_CHARS}
    lines = text.splitlines()
    scored = []
    for number, line in enumerate(lines):
        stripped = line.strip()
        score = sum(weights.get(token, 0.0) ** 2 for token in set(tokenize(stripped)) & wanted)
        if stripped.startswith(COMMENTS):
            score /= 2
        if stripped in quoted:
            score *= 4
        if score:
            scored.append((score, number))
    chosen: list[int] = []
    for _, number in sorted(scored, key=lambda item: (-item[0], item[1])):
        if all(abs(number - other) > 2 * CONTEXT + 1 for other in chosen):
            chosen.append(number)
        if len(chosen) == SNIPPETS:
            break
    excerpts = []
    for number in sorted(chosen):
        window = range(max(number - CONTEXT, 0), min(number + CONTEXT + 1, len(lines)))
        indent = min((len(lines[n]) - len(lines[n].lstrip()) for n in window if lines[n].strip()), default=0)
        excerpts.append("\n".join(f"{n + 1:>5}: {lines[n][indent:][:LINE_CHARS]}" for n in window))
    return "\n  ...\n".join(excerpts)
