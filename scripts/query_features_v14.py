"""Experimental, source-traceable query views; no gold or article IDs as inputs."""

from collections import Counter
from functools import lru_cache
import math
import re

import numpy as np

from index.bm25 import tokenize

# Deliberately narrow: a slash-number alone may be a medical registration number.
FOOTER = re.compile(
    r"(?im)^\s*(?:ОБЩЕСТВО С ОГРАНИЧЕННОЙ ОТВЕТСТВЕННОСТЬЮ|ООО)[^\n]*"
    r"\b[\w-]+\.(?:ru|рф|com)\s+\d+\s*/\s*\d+\s*$"
)
PAGE = re.compile(r"(?im)^\s*страница\s+\d+\s+из\s+\d+\s*$")
FORM_END = re.compile(
    r"Указание на обжалуемые действия[^\n]*доводы жалобы\.[*_]*", re.I
)
ANCHOR = re.compile(r'<a\s+id="[^"]*"\s*>\s*</a>', re.I)

# Observed textual signals, not established legal violations. Every query flag
# must have a supporting source paragraph. Missing flags mean unknown, not false.
DOCUMENTS = {
    "описание объекта закупки": r"описани\w*\s+объекта\s+закупки|техническ\w*\s+задани\w*",
    "проект контракта": r"проект\w*\s+контракт\w*",
    "извещение": r"извещени\w*",
    "требования к заявке": r"требовани\w*\s+к\s+(?:содержани\w*\s+)?заявк\w*|инструкци\w*\s+по\s+заполнени\w*",
}
OBJECTS = {
    "характеристики объекта закупки": r"характеристик\w*|показател\w*|параметр\w*|описани\w*\s+объекта|товарн\w*\s+знак\w*",
    "требования к участникам": r"требовани\w*\s+к\s+участник\w*|квалификаци\w*\s+участник\w*|членств\w*\s+в\s+СРО",
    "состав заявки": r"состав\w*\s+заявк\w*|содержани\w*\s+заявк\w*|заявк\w*\s+должн\w*\s+содержать",
    "срок исполнения": r"срок\w*\s+(?:исполнени\w*|поставк\w*|оказани\w*|выполнени\w*)|дат\w*\s+(?:передачи|начала|окончания)",
    "место исполнения": r"мест\w*\s+(?:проведени\w*|выполнени\w*|оказани\w*|поставк\w*)",
    "оплата": r"оплат\w*|финансов\w*\s+обеспечени\w*|финансировани\w*",
    "приемка": r"при[её]мк\w*",
    "оценка заявок": r"критери\w*\s+оценк\w*|поряд\w*\s+оценк\w*",
    "национальный режим": r"национальн\w*\s+режим\w*|стран\w*\s+происхождени\w*",
}
DEFECTS = {
    "заявлено противоречие или различие": r"противореч\w*|расхождени\w*|несогласован\w*|разн\w*\s+(?:мест\w*|дат\w*|срок\w*|значени\w*|населен\w*)",
    "заявлена неполнота": r"не\s+указан\w*|не\s+установлен\w*|отсутств\w*|не\s+содержит",
    "заявлена неопределенность": r"неопредел[её]н\w*|неоднознач\w*|не\s+позволяет\s+(?:определить|установить)|неясн\w*",
    "заявлено ограничение или избыточное требование": r"огранич\w*\s+конкуренц\w*|избыточ\w*|необоснован\w*|единственн\w*\s+производител\w*|невозмож\w*",
}


def labels(text, patterns):
    return [label for label, pattern in patterns.items() if re.search(pattern, text, re.I)]


def clean_view(text):
    """Return a search view, original-offset deletion log, and offset-aligned text."""
    edits = []
    form = FORM_END.search(text)
    if form and "Наименование, фирменное наименование" in text[:form.start()]:
        edits.append((0, form.end(), "complaint_form_header"))
    for reason, pattern in (("footer", FOOTER), ("page_label", PAGE), ("html_anchor", ANCHOR)):
        edits.extend((m.start(), m.end(), reason) for m in pattern.finditer(text))
    edits.sort()
    nonoverlap = []
    for start, end, reason in edits:
        if nonoverlap and start < nonoverlap[-1][1]:
            continue
        nonoverlap.append((start, end, reason))
    aligned = list(text)
    ledger = []
    for start, end, reason in nonoverlap:
        # Retain newlines so paragraph coordinates remain recoverable.
        aligned[start:end] = ["\n" if c == "\n" else " " for c in text[start:end]]
        ledger.append(dict(start=start, end=end, reason=reason, quote=text[start:end]))
    aligned = "".join(aligned)
    clean = re.sub(r"\*\*|__", "", aligned)
    clean = re.sub(r"(?m)^\s*#{1,6}\s+", "", clean)
    clean = re.sub(r",\s*,", ",", clean)
    clean = " ".join(clean.split())
    return clean, ledger, aligned


def features(argument):
    """Extract complete paragraphs about an alleged defect; no case-specific rules."""
    _, _, aligned = clean_view(argument)
    blocks = list(re.finditer(r"\S[^\n]*(?:\n(?!\s*\n)[^\n]+)*", aligned))
    selected = set()
    for i, block in enumerate(blocks):
        text = block.group()
        previous_subject = i > 0 and (labels(blocks[i - 1].group(), OBJECTS)
                                      or labels(blocks[i - 1].group(), DOCUMENTS))
        if labels(text, DEFECTS) and (labels(text, OBJECTS) or labels(text, DOCUMENTS) or previous_subject):
            selected.add(i)
            # A preceding paragraph can carry the actual contested quotation.
            if i and (labels(blocks[i - 1].group(), OBJECTS) or labels(blocks[i - 1].group(), DOCUMENTS)):
                selected.add(i - 1)
    evidence = []
    for i in sorted(selected):
        start, end = blocks[i].span()
        # Source excerpt is exact. Clean text is derived from this excerpt only.
        quote = argument[start:end]
        cleaned, _, _ = clean_view(quote)
        evidence.append(dict(start=start, end=end, quote=quote, clean=cleaned,
                             documents=labels(cleaned, DOCUMENTS), objects=labels(cleaned, OBJECTS),
                             defects=labels(cleaned, DEFECTS)))
    fields = {name: sorted({label for item in evidence for label in item[name]})
              for name in ("documents", "objects", "defects")}
    header = []
    for title, name in (("Документы", "documents"), ("Предмет довода", "objects"), ("Заявленные дефекты", "defects")):
        if fields[name]:
            header.append(title + ": " + "; ".join(fields[name]))
    text = "\n".join(header + (["Подтверждающие фрагменты:"] if evidence else [])
                     + [item["clean"] for item in evidence])
    return dict(**fields, evidence=evidence, text=text)


def prepare(query):
    argument, sep, claim = query.partition("\nОспариваемое условие:")
    if not sep or not argument.startswith("Довод участника: ") or not claim.strip():
        raise ValueError("expected full argument + claim")
    argument = argument.removeprefix("Довод участника: ")
    clean_arg, edits, _ = clean_view(argument)
    clean_claim, claim_edits, _ = clean_view(claim)
    if not clean_arg or not clean_claim:
        raise ValueError("cleaning removed an entire input")
    structured = features(argument)
    return dict(argument=argument, claim=claim, clean_argument=clean_arg,
                clean_query=f"Довод участника: {clean_arg}\nОспариваемое условие: {clean_claim}",
                edits=edits, claim_edits=claim_edits, features=structured)


def weighted_bm25(index, query, mode="raw"):
    if mode == "raw":
        return index.get_scores(tokenize(query))
    if mode not in {"binary", "log"}:
        raise ValueError(mode)
    # Reuse immutable single-term document scores across ablations and cases.
    # This preserves summation order and never depends on case labels.
    if not hasattr(index, "_v14_term_scores"):
        index._v14_term_scores = {}
    score = np.zeros(index.corpus_size)
    for token, count in Counter(tokenize(query)).items():
        if token not in index.idf:
            continue
        if token not in index._v14_term_scores:
            index._v14_term_scores[token] = index.get_scores([token])
        weight = 1. if mode == "binary" else 1. + math.log(count)
        score += weight * index._v14_term_scores[token]
    return score


@lru_cache(maxsize=8192)
def norm_fields(norm_text):
    return (frozenset(labels(norm_text, OBJECTS)), frozenset(labels(norm_text, DOCUMENTS)))


def compatibility(query_features, norm_text):
    """Soft lexical field agreement, not a legal relevance decision.

    Defect labels are deliberately excluded: they are allegations, and a bare
    'contradiction' cannot establish a relationship between two facts.
    """
    components = []
    for field, present in zip(("objects", "documents"), norm_fields(norm_text), strict=True):
        wanted = set(query_features[field])
        if wanted:
            components.append(len(wanted & present) / len(wanted))
    return sum(components) / len(components) if components else 0.
