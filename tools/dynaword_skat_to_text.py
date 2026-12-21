"""Turn the Skatterådet decisions in Danish Dynaword's `skat` subset into the text layout the other tools read.

    python tools/dynaword_skat_to_text.py --years 2006-2014

Dynaword (danish-foundation-models/danish-dynaword, subset `skat`, labelled CC-0 by Dynaword) holds decisions
published on skat.dk as SKM numbers, 2006 to 2020. Its text has every line break removed, so a decision reads
"... Spørgsmål: <question> Svar: Ja Beskrivelse af de faktiske forhold <facts> ... SKATs indstilling og
begrundelse ... Lovgrundlag ... Begrundelse ... Indstilling ... Skatterådets afgørelse og begrundelse ...".
This script puts the section headings back on their own lines, writes data/text/skm_<year>_<number>.txt and one
row per decision in data/index_dynaword.jsonl, which tools/build_auto_items.mjs reads with --index.

A decision is skipped, and counted by reason, when its layout cannot be restored without guessing:
  - no question, answer, facts or agency section is found;
  - an answer is anything but Ja, Nej, Bortfalder or Afvises, alone or with a bare pointer to the reasoning
    ("Ja, se SKATs indstilling og begrundelse"); a qualified answer ("Ja, se dog ...") cannot be told from the
    start of the next answer once the line breaks are gone;
  - the questions cannot be split into as many parts as there are answers;
  - with several questions, the agency's section does not carry one "Spørgsmål N" heading per question.
A sub-heading inside the agency's section (Lovgrundlag, Praksis, Begrundelse, Indstilling, Spørgsmål N) is
recognised as a capitalised word that follows the end of a sentence and is followed by the start of another.

Dynaword gives no decision date. The year of the SKM number, which is the year of publication on skat.dk, is
written as the date, with nothing finer. Needs pyarrow and huggingface_hub.
"""
import argparse
import collections
import json
import re
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
AGENCY = r"(?:SKATs|SKATS|SKAT's|Skatteministeriets|Skattestyrelsens) indstilling og begrundelse"
UPPER = r"[A-ZÆØÅ§\d\"“”„»«(]"
ANSWER = r"(?:Ja|Nej|Bortfalder|Afvises)"
# "Ja, se SKATs indstilling og begrundelse": a plain answer with a pointer to the reasoning. "Ja, se dog ..." is not.
TAIL = r"(?:[.,]? [Ss]e (?:SKATs |SKATS |Skatteministeriets )?(?:sagsfremstilling og begrundelse|indstilling(?:en)?(?: og begrundelse)?|begrundelse[n]?))?"
NUMBER = r"(?:(?:Spm\.?|Spørgsmål|Ad(?: spørgsmål)?) ?)?\d+[.:)]? ?"
# Danish does not capitalise common nouns, so "Praksis" or "Begrundelse" with a capital and a new sentence after it is
# a heading wherever it stands. "Spørgsmål N" also opens ordinary sentences, so it must follow the end of one.
SUB = re.compile(rf"(^|[.!?:;)\"”»\]] )((?:Ad spørgsmål|Spørgsmål) \d+(?: ?(?:og|[-–,]) ?\d+)*):? (?={UPPER})"
                 rf"|(?<!\w)()(Lovgrundlag|Forarbejder|Praksis|Begrundelse|Indstilling):? (?={UPPER})")


def split_questions(seg, n):
    """The n questions in the flattened question list, or None."""
    seg = seg.strip()
    if n == 1:
        return [re.sub(rf"^{NUMBER}", "", seg)] if not re.match(r"^\D*\b2[.:)] ", seg) else None
    for mark in (r"(?:Spm\.?|Spørgsmål) ?(\d+)[.:)]? ", r"(\d+)[.)] "):
        hits = [m for m in re.finditer(rf"(?:^|(?<=[?.] )){mark}", seg)]
        if [int(m.group(1)) for m in hits] == list(range(1, n + 1)) and hits[0].start() == 0:
            return [seg[a.end():b.start() if b else None].strip() for a, b in zip(hits, hits[1:] + [None])]
    parts = [p.strip() for p in re.split(r"(?<=\?) ", seg) if p.strip()]
    return parts if len(parts) == n and all(p.endswith("?") for p in parts) else None


def convert(text):
    """(restored text, None) or (None, reason it was skipped)."""
    f = re.search(r"(?:Beskrivelse af de faktiske forhold|(?<=[.!?] )Faktiske forhold):? ", text)
    if not f:
        return None, "no facts heading"
    head = re.match(rf"^(?P<summary>.*?)\bSpørgsmål:? (?P<q>.+?) Svar:? (?P<a>(?:(?:{NUMBER})?{ANSWER}{TAIL}[.,;]? ?)+)$", text[:f.start()].strip())
    if not head:
        return None, "no plain question and answer list"
    answers = re.findall(rf"{ANSWER}{TAIL}", head["a"])
    questions = split_questions(head["q"], len(answers))
    if not questions:
        return None, "questions and answers do not pair up"

    rest = text[f.end():]
    # the heading, not a mention such as "Skatterådet tiltræder SKATs indstilling og begrundelse."
    agency = re.search(rf"(?<!tiltræder )(?<!til )(?<!af )(?<!jf\. )(?<![Ss]e )({AGENCY}):? (?={UPPER})", rest)
    if not agency:
        return None, "no agency section"
    own = re.search(rf"(Spørgers (?:eventuelle )?opfattelse og begrundelse|(?:^|(?<=[.!?:)\"”] ))Spørgers (?:eventuelle )?opfattelse):? (?={UPPER})", rest[:agency.start()])
    facts = rest[:own.start() if own else agency.start()].strip()
    council = [m for m in re.finditer(r"Skatterådets afgørelse og begrundelse:? ", rest[agency.end():])]
    body = rest[agency.end():agency.end() + council[-1].start()] if council else rest[agency.end():]
    body = SUB.sub(lambda m: f"{(m.group(1) or '').rstrip()}\n{(m.group(2) or m.group(4)).replace('Ad spørgsmål', 'Spørgsmål')}\n", body).strip()
    blocks = re.findall(r"^Spørgsmål (\d+)", body, flags=re.M)
    if len(answers) == 1 and not blocks:
        body = "Spørgsmål 1\n" + body  # one question: the whole section is about it
    elif len(set(map(int, blocks))) < len(answers) and not re.search(r"^Spørgsmål \d+ ?(og|[-–,])", body, flags=re.M):
        return None, "agency section lacks a heading per question"
    if not facts:
        return None, "empty facts"

    summary = head["summary"].strip()
    out = [f"# {summary[:150]}", "", summary, "", "## Spørgsmål", *[f"{i}. {q}" for i, q in enumerate(questions, 1)], "",
           "## Svar", *[f"{i}. {a}" for i, a in enumerate(answers, 1)], "", "## Beskrivelse af de faktiske forhold", facts, ""]
    if own:
        out += ["## Spørgers opfattelse og begrundelse", rest[own.end():agency.start()].strip(), ""]
    out += [f"## {agency.group(1)}", body, ""]
    if council:
        out += ["## Skatterådets afgørelse og begrundelse", rest[agency.end() + council[-1].end():].strip(), ""]
    return "\n".join(out), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2006-2014")
    ap.add_argument("--text-dir", default=str(ROOT / "data" / "text"))
    ap.add_argument("--index", default=str(ROOT / "data" / "index_dynaword.jsonl"))
    a = ap.parse_args()
    first, last = map(int, a.years.split("-"))
    src = hf_hub_download("danish-foundation-models/danish-dynaword", "data/skat/data.parquet", repo_type="dataset",
                          local_dir=str(ROOT / "data" / "dynaword_skat"))
    stats, rows = collections.Counter(), []
    for r in pq.read_table(src).to_pylist():
        m = re.fullmatch(r"skat_SKM(\d{4})\.(\d+)\.SR", r["id"])
        if not m or not first <= int(m.group(1)) <= last:
            continue
        stats["decisions"] += 1
        text, why = convert(r["text"])
        if why:
            stats["skipped: " + why] += 1
            continue
        stats["written"] += 1
        stem = f"skm_{m.group(1)}_{m.group(2)}"
        (Path(a.text_dir) / f"{stem}.txt").write_text(text, encoding="utf-8", newline="\n")
        rows.append({"eli": stem.replace("_", "/"), "type": "AFG#dynaword", "authority": "Skatterådet", "title": text.split("\n", 1)[0][2:],
                     "signed": m.group(1), "published": m.group(1), "skm": r["id"][5:], "source": "dynaword-skat", "kept": True})
    Path(a.index).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8", newline="\n")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
