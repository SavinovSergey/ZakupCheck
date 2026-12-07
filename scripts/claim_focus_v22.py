"""Select source-grounded complaint windows related to the verified claim.

No gold IDs or article/norm labels are used. This is diagnostic query selection,
not an assertion that the extracted window states a legal violation.
"""

import math
import re

from scripts.query_features_v14 import prepare
from index.bm25 import tokenize


SENTENCE = re.compile(r"[^.!?;\n]+(?:[.!?;]+|(?=\n)|$)")
ALLEGATION = re.compile(r"заказчик\w*\s+(?:установ\w*|указ\w*|не\s+примен\w*)|"
                        r"установлен\w*|не\s+соответств\w*|неправомер\w*|"
                        r"необоснован\w*|оспарива\w*|наруш\w*|неприменени\w*|"
                        r"огранич\w*\s+конкуренц\w*", re.I)
LEGAL_PREFACE = re.compile(r"^\s*(?:согласно|в соответствии|в силу|на основании)\b", re.I)
ADMIN = re.compile(r"сведения о заказчике|юридический адрес|почтовый адрес|"
                   r"контактное лицо|номер контактного телефона", re.I)


def terms(text):
    # Prefix matching tolerates simple Russian inflections without changing
    # the law index tokenizer used in the actual retrieval experiment.
    return {t[:5] for t in tokenize(text) if len(t) >= 4 and t.isalpha()}


def windows(argument, max_chars=800):
    """Return exact, nonempty source spans without rewriting their contents."""
    pieces = []
    for m in SENTENCE.finditer(argument):
        start, end = m.span()
        while start < end and argument[start].isspace():
            start += 1
        while end > start and argument[end - 1].isspace():
            end -= 1
        if start >= end:
            continue
        if end - start <= max_chars:
            pieces.append((start, end))
        else:
            for left in range(start, end, max_chars):
                pieces.append((left, min(left + max_chars, end)))
    result = []
    group = []
    for start, end in pieces:
        if group and (end - group[0][0] > max_chars or
                      "\n\n" in argument[group[-1][1]:start]):
            result.append((group[0][0], group[-1][1]))
            group = []
        group.append((start, end))
    if group:
        result.append((group[0][0], group[-1][1]))
    return [dict(start=a, end=b, quote=argument[a:b]) for a, b in result]


def extract(query, max_windows=2):
    view = prepare(query)
    argument, claim = view["argument"], view["claim"]
    claim_terms = terms(claim)
    spans = windows(argument)
    for row in spans:
        tt = terms(row["quote"])
        matched = claim_terms & tt
        lexical = len(matched) / math.sqrt(max(1, len(claim_terms)) * max(1, len(tt)))
        allegation = bool(ALLEGATION.search(row["quote"]))
        legal_preface = bool(LEGAL_PREFACE.match(row["quote"]))
        admin = bool(ADMIN.search(row["quote"]))
        length_factor = min(1., len(row["quote"]) / 160) ** .5
        row.update(claim_overlap=round(lexical, 6), matched_claim_terms=sorted(matched),
                   allegation_cue=allegation, legal_preface=legal_preface,
                   administrative=admin,
                   score=round((lexical + (.025 if allegation else 0.)) *
                               (1.3 if allegation else 1.) *
                               (.7 if legal_preface else 1.) *
                               (.3 if admin else 1.) * length_factor, 6))
    ranked = sorted(spans, key=lambda x: (-x["score"], x["start"]))
    chosen = sorted(ranked[:max_windows], key=lambda x: x["start"])
    focus = "\n".join(r["quote"] for r in chosen)
    assert all(argument[r["start"]:r["end"]] == r["quote"] for r in chosen)
    usable = (len(focus) >= 200 and
              any(r["allegation_cue"] for r in chosen) and
              any(r["matched_claim_terms"] for r in chosen))
    return dict(argument_chars=len(argument), claim_chars=len(claim),
                windows_total=len(spans), selected=chosen, focus=focus,
                focus_chars=len(focus), has_claim_overlap=any(r["matched_claim_terms"] for r in chosen),
                usable=usable)
