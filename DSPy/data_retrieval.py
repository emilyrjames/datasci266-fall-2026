"""MS input validation and a label-blind, article-filtered PMC TF-IDF index."""
import csv
import hashlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def normalize(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sentences(value):
    # Use dataset boundaries, never a generic clinical sentence splitter.
    if isinstance(value, list):
        return [str(s) for s in value]
    matches = list(re.finditer(r"(?m)^\s*(\d+)\s*\|\s*", value))
    if not matches or [int(m[1]) for m in matches] != list(range(len(matches))):
        raise ValueError("Expected contiguous zero-based 'id | sentence' lines")
    return [value[m.end():matches[i+1].start() if i+1 < len(matches) else len(value)].strip()
            for i, m in enumerate(matches)]


def validate_row(row):
    row = dict(row)
    parts = sentences(row["sentences"])
    if not parts or normalize(" ".join(parts)) != normalize(row["text"]):
        raise ValueError(f"{row['text_id']}: sentence/text mismatch")
    flag = row["error_flag"]
    if flag not in (True, False, 0, 1):
        raise ValueError("Invalid error flag")
    if flag:
        i = int(row["error_sentence_id"])
        target = row["error_sentence"].strip()
        if not 0 <= i < len(parts) or normalize(target) not in normalize(parts[i]):
            raise ValueError(f"{row['text_id']}: error sentence does not match its ID")
        # Some upstream labels refer to a substring of a numbered segment or add
        # terminal punctuation. Keep boundaries unchanged and record the discrepancy.
        row["annotation_span_mismatch"] = parts[i].strip() != target
        if is_na(row["corrected_sentence"]):
            raise ValueError("Error example lacks a correction")
    row["sentence_list"] = parts
    return row


def is_na(text):
    return str(text).strip().upper().rstrip(".") in ("NA", "N/A", "")


def load_ms(revision="main", cache_dir=None):
    from datasets import load_dataset
    ds = load_dataset("mkieffer/MEDEC-MS", revision=revision, cache_dir=cache_dir)
    expected = {"train": 2189, "validation": 574, "test": 597}
    rows = {}
    for split, count in expected.items():
        if len(ds[split]) != count:
            raise ValueError(f"Unexpected {split} size: {len(ds[split])}")
        rows[split] = [validate_row(r) for r in ds[split]]
    seen_ids, seen_text = set(), set()
    for split, records in rows.items():
        ids = {r["text_id"] for r in records}
        texts = {normalize(r["text"]) for r in records}
        if len(ids) != len(records) or ids & seen_ids or texts & seen_text:
            raise ValueError(f"Duplicate IDs or cross-split exact text overlap: {split}")
        seen_ids |= ids
        seen_text |= texts
    return rows, {s: ds[s]._fingerprint for s in rows}


def windows(text, size=180, stride=140):
    words = text.split()
    for start in range(0, len(words), stride):
        yield " ".join(words[start:start + size])
        if start + size >= len(words):
            break


def build_index(csv_path, ms_rows, destination, max_patients=None, threshold=0.85):
    """Screen all MS input texts only; exclude the entire PMID of any match.

    Threshold is a fixed experiment choice, not a guarantee of no contamination.
    Include both full cases and windows when screening; fit IDF on PMC only.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    docs, full_cases = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for n, row in enumerate(csv.DictReader(f)):
            if max_patients is not None and n >= max_patients:
                break
            text = row["patient"].strip()
            if not text:
                continue
            meta = {k: row[k] for k in ("patient_uid", "PMID")}
            if not all(meta.values()):
                raise ValueError("PMC provenance missing")
            full_cases.append({**meta, "text": text})
            docs.extend({**meta, "text": chunk, "chunk": i}
                        for i, chunk in enumerate(windows(text)))
    if not docs:
        raise ValueError("Empty PMC corpus")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=150000,
                                 sublinear_tf=True, dtype=np.float32)
    matrix = vectorizer.fit_transform([d["text"] for d in docs])
    audit_docs = docs + full_cases
    from scipy.sparse import vstack
    audit_matrix = vstack([matrix, vectorizer.transform([d["text"] for d in full_cases])]).tocsr()
    source_cases = {}
    for row in ms_rows:
        if row.get("PMID"):
            source_cases.setdefault(str(row["PMID"]), []).append(row["text_id"])
    audit = [
        {"text_id": text_id, "patient_uid": doc["patient_uid"],
         "PMID": doc["PMID"], "same_source_pmid": True}
        for doc in full_cases for text_id in source_cases.get(doc["PMID"], [])
    ]
    blocked = {match["PMID"] for match in audit}
    # No gold error flags, locations, corrections, or corrected texts enter this audit.
    for start in range(0, len(ms_rows), 32):
        batch = ms_rows[start:start+32]
        similarities = (vectorizer.transform([r["text"] for r in batch]) @ audit_matrix.T).tocoo()
        for i, j, score in zip(similarities.row, similarities.col, similarities.data):
            if score >= threshold:
                doc = audit_docs[j]
                blocked.add(doc["PMID"])
                audit.append({"text_id": batch[i]["text_id"], "patient_uid": doc["patient_uid"],
                              "PMID": doc["PMID"], "cosine": float(score)})
    # Exact substring screening catches matches hidden by much longer case reports.
    normalized_ms = [(r["text_id"], normalize(r["text"])) for r in ms_rows]
    for doc in full_cases:
        body = normalize(doc["text"])
        for text_id, query in normalized_ms:
            if query in body or body in query:
                blocked.add(doc["PMID"])
                audit.append({"text_id": text_id, "patient_uid": doc["patient_uid"],
                              "PMID": doc["PMID"], "exact_containment": True})
    keep = [i for i, d in enumerate(docs) if d["PMID"] not in blocked]
    if not keep:
        raise ValueError("Overlap filter removed the entire corpus")
    # Keep pre-filter IDF so the recorded audit threshold and retrieval space agree.
    joblib.dump({"vectorizer": vectorizer, "matrix": matrix[keep],
                 "docs": [docs[i] for i in keep]}, destination / "index.joblib")
    manifest = {"source": str(Path(csv_path).resolve()), "source_sha256": digest(csv_path),
                "max_patients": max_patients, "patients_read": len(full_cases),
                "retained_chunks": len(keep), "excluded_pmids": sorted(blocked),
                "audit_threshold": threshold, "audit_inputs": len(ms_rows),
                "audit_input_sha256": hashlib.sha256(json.dumps(normalized_ms).encode()).hexdigest(),
                "method": "PMC-only word 1-2gram TF-IDF; cosine and exact containment; PMID exclusion"}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (destination / "overlap_audit.json").write_text(json.dumps(audit, indent=2))
    return manifest


class Retriever:
    def __init__(self, path, k=3, max_chars=12000):
        # Load only locally generated/trusted joblib files.
        self.data = joblib.load(Path(path) / "index.joblib")
        self.k, self.max_chars = k, max_chars

    def search(self, text):
        scores = (self.data["vectorizer"].transform([text]) @ self.data["matrix"].T).toarray()[0]
        order = np.argsort(-scores, kind="stable")
        found, pmids, used = [], set(), 0
        for i in order:
            doc = self.data["docs"][i]
            if scores[i] <= 0 or len(found) >= self.k:
                break
            if doc["PMID"] in pmids:
                continue
            if used + len(doc["text"]) > self.max_chars:
                continue
            found.append({**doc, "score": float(scores[i])})
            used += len(doc["text"])
            pmids.add(doc["PMID"])
        return found


def evidence_text(hits):
    return json.dumps(hits, ensure_ascii=False) if hits else "No retrieved evidence."
