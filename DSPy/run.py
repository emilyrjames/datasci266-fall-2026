"""Prepare, compile, and evaluate the PMC adaptation. Run --help for commands."""
import argparse
import importlib.metadata
import json
import os
import random
from pathlib import Path

from data_retrieval import Retriever, build_index, digest, evidence_text, load_ms


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def read_prepared(path, split):
    return [json.loads(s) for s in (Path(path) / f"{split}.jsonl").read_text().splitlines()]


def select(rows, n, seed=42, errors_only=False):
    chosen = [r for r in rows if r["error_flag"] or not errors_only]
    random.Random(seed).shuffle(chosen)
    return chosen if n is None else chosen[:n]


def prepare(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rows, fingerprints = load_ms(args.revision, args.cache_dir or str(out / "hf-cache"))
    for split, records in rows.items():
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    audit_inputs = [{"text_id": r["text_id"], "text": r["text"]}
                    for split in rows.values() for r in split]
    manifest = build_index(args.pmc, audit_inputs, out / "index", args.max_patients, args.overlap_threshold)
    write_json(out / "data_manifest.json", {"dataset": "mkieffer/MEDEC-MS",
               "revision": args.revision, "fingerprints": fingerprints,
               "split_sha256": {s: digest(out / f"{s}.jsonl") for s in rows},
               "index": manifest, "test_labels_used_for_optimization": False,
               "annotation_span_mismatches": [r["text_id"] for split in rows.values()
                    for r in split if r.get("annotation_span_mismatch")]})
    print(json.dumps(manifest, indent=2))


def configure(args):
    import dspy
    if not args.model:
        raise ValueError("Set MS_LM_MODEL or supply --model provider/model. No model is silently substituted.")
    kwargs = {"temperature": args.temperature, "max_tokens": args.max_tokens, "top_p": 1.0}
    if args.api_base:
        kwargs["api_base"] = args.api_base
    dspy.configure(lm=dspy.LM(args.model, **kwargs))


def examples(rows, retriever, correction=True, no_retrieval=False):
    import dspy
    for r in rows:
        evidence = evidence_text([] if no_retrieval else retriever.search(r["text"]))
        if correction:
            yield dspy.Example(note=r["text"], error_sentence=r["error_sentence"], evidence=evidence,
                               corrected_sentence=r["corrected_sentence"]).with_inputs(
                                   "note", "error_sentence", "evidence")
        else:
            yield dspy.Example(note=r["text"], evidence=evidence, error_flag=bool(r["error_flag"])
                               ).with_inputs("note", "evidence")


def run_manifest(args):
    versions = {}
    for package in ("dspy", "datasets", "scikit-learn", "numpy", "rouge-score"):
        versions[package] = importlib.metadata.version(package)
    return {"arguments": vars(args), "versions": versions,
            "data_manifest_sha256": digest(Path(args.data) / "data_manifest.json"),
            "model_training": "DSPy prompt/example optimization; no model weight updates"}


def compile_program(args):
    import dspy
    from pipeline import Correction, Detect, compile_module, correction_metric, detection_metric
    configure(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    retriever = Retriever(Path(args.data) / "index", args.k)
    manifest = run_manifest(args)
    if not args.detector_only:
        train = select(read_prepared(args.data, "train"), args.train_limit, errors_only=True)
        val = select(read_prepared(args.data, "validation"), args.val_limit, errors_only=True)
        if not train or not val:
            raise ValueError("Both training and validation need error examples")
        program = compile_module(Correction(), list(examples(train, retriever, no_retrieval=args.no_retrieval)),
                                 list(examples(val, retriever, no_retrieval=args.no_retrieval)),
                                 correction_metric, args.demos, args.candidates)
        program.save(str(out / "correction.json"))
        manifest["correction_train_ids"] = [r["text_id"] for r in train]
        manifest["correction_validation_ids"] = [r["text_id"] for r in val]
    if args.with_detector or args.detector_only:
        tr = select(read_prepared(args.data, "train"), args.train_limit)
        va = select(read_prepared(args.data, "validation"), args.val_limit)
        if not tr or not va or any({int(r["error_flag"]) for r in split} != {0, 1} for split in (tr, va)):
            raise ValueError("Detector training and validation must each include both labels; increase sample limits")
        detector = compile_module(dspy.ChainOfThought(Detect),
            list(examples(tr, retriever, False, args.no_retrieval)),
            list(examples(va, retriever, False, args.no_retrieval)),
            detection_metric, args.demos, args.candidates)
        detector.save(str(out / "detector.json"))
        manifest["detector_train_ids"] = [r["text_id"] for r in tr]
        manifest["detector_validation_ids"] = [r["text_id"] for r in va]
    write_json(out / "manifest.json", manifest)


def predict_detection(note, detector, retriever, no_retrieval=False):
    """One detector call; no location, reference, or correction input required."""
    from pipeline import binary_flag
    hits = [] if no_retrieval else retriever.search(note)
    prediction = detector(note=note, evidence=evidence_text(hits))
    return {"error_flag": binary_flag(prediction.error_flag),
            "retrieved": hits, "status": "ok"}


def summarize_detection(records):
    if not records:
        raise ValueError("Empty detection evaluation")
    # Third column makes failures explicit rather than mislabeling them as negatives.
    counts = [[0, 0, 0], [0, 0, 0]]
    for r in records:
        gold = r["gold_error_flag"]
        if gold not in (0, 1):
            raise ValueError("Invalid gold detection flag")
        pred = r["error_flag"] if r["status"] == "ok" else -1
        if pred not in (-1, 0, 1):
            raise ValueError("Invalid predicted detection flag")
        counts[gold][2 if pred == -1 else pred] += 1
    tn, fp, failed_negative = counts[0]
    fn, tp, failed_positive = counts[1]
    failed = failed_negative + failed_positive
    completed = tn + fp + fn + tp
    def ratio(a, b):
        return a / b if b else 0.0
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    standard = {
        "precision": precision, "recall": recall,
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "macro_f1": (ratio(2 * tp, 2 * tp + fp + fn) + ratio(2 * tn, 2 * tn + fp + fn)) / 2,
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2 if tp + fn and tn + fp else None,
    }
    result = {"mode": "detection", "n": len(records), "completed": completed, "failed": failed,
              "n_gold_errors": sum(counts[1]), "n_gold_no_error": sum(counts[0]),
              "error_flag_accuracy": (tp + tn) / len(records),
              "coverage": completed / len(records), "positive_class": "error",
              "confusion_matrix": {"rows": ["no_error", "error"],
                                   "columns": ["no_error", "error", "failed"], "counts": counts},
              "tn": tn, "fp": fp, "fn": fn, "tp": tp,
              "metrics_complete": failed == 0,
              "zero_division": 0,
              "failure_policy": "Accuracy counts failures as incorrect; class metrics withheld if any failures."}
    result.update({k: v if not failed else None for k, v in standard.items()})
    if failed:
        result["completed_only"] = {**standard, "n": completed,
                                     "accuracy": (tp + tn) / completed if completed else None}
    return result


def predict_one(row, correction, detector, locator, retriever, mode, no_retrieval=False):
    # Access gold locations only in the explicitly named oracle experiment.
    note, parts = row["text"], row["sentence_list"]
    hits = [] if no_retrieval else retriever.search(note)
    evidence = evidence_text(hits)
    if mode == "oracle":
        location = int(row["error_sentence_id"])
    else:
        detection = detector(note=note, evidence=evidence)
        if not detection.error_flag:
            return {"error_flag": 0, "error_sentence_id": -1, "corrected_sentence": "NA",
                    "corrected_text": note, "retrieved": hits, "status": "ok"}
        numbered = "\n".join(f"{i} | {s}" for i, s in enumerate(parts))
        location = locator(numbered_note=numbered,
                           suspect_claim=detection.suspect_claim).error_sentence_id
    if not 0 <= location < len(parts):
        raise ValueError(f"Predicted sentence ID out of range: {location}")
    original = row.get("target_sentence", parts[location]) if mode == "oracle" else parts[location]
    corrected = correction(note=note, error_sentence=original, evidence=evidence).corrected_sentence
    # Preserve every byte outside the target sentence. Find the correct occurrence
    # sequentially so identical sentences do not cause replacement of the wrong one.
    end = 0
    for part in parts[:location + 1]:
        start = note.find(part, end)
        if start < 0:
            raise ValueError("Sentence cannot be located verbatim in original note")
        end = start + len(part)
    if original != parts[location]:
        # Upstream annotations can select a sub-sentence or append a full stop.
        target = original if original in parts[location] else original.rstrip(".")
        offset = parts[location].find(target)
        if offset < 0:
            raise ValueError("Annotated target is not a verbatim span of its numbered segment")
        start += offset
        end = start + len(target)
    return {"error_flag": 1, "error_sentence_id": location, "corrected_sentence": corrected,
            "corrected_text": note[:start] + corrected + note[end:], "retrieved": hits, "status": "ok"}


def summarize(records, mode):
    if mode == "detection":
        return summarize_detection(records)
    from pipeline import SCORER
    if not records:
        raise ValueError("Empty evaluation")
    error_rows = [r for r in records if r["gold_error_flag"]]
    def rouge(row, metric):
        if row["status"] != "ok" or not row["error_flag"]:
            return 0.0
        return SCORER.score(row["reference"], row["corrected_sentence"])[metric].fmeasure
    result = {"mode": mode, "n": len(records), "n_gold_errors": len(error_rows),
              "failed": sum(r["status"] != "ok" for r in records)}
    for name in ("rouge1", "rougeL"):
        result[name + "_error_cases"] = (sum(rouge(r, name) for r in error_rows) / len(error_rows)
                                           if error_rows else None)
        if mode == "pipeline":
            result[name + "_composite"] = sum(
                (float(r["status"] == "ok" and not r["error_flag"]) if not r["gold_error_flag"]
                 else rouge(r, name)) for r in records) / len(records)
    if mode == "pipeline":
        result["error_flag_accuracy"] = sum(r["status"] == "ok" and r["error_flag"] == r["gold_error_flag"]
                                             for r in records) / len(records)
        result["sentence_id_accuracy"] = sum(r["status"] == "ok" and
            r["error_sentence_id"] == r["gold_error_sentence_id"] for r in records) / len(records)
    result["official_aggregate"] = None  # Requires BERTScore and BLEURT-20; never substitute ROUGE-L.
    result["by_error_type"] = {}
    for category in sorted({r["error_type"] for r in error_rows}):
        group = [r for r in error_rows if r["error_type"] == category]
        result["by_error_type"][category] = {"n": len(group),
            "rouge1": sum(rouge(r, "rouge1") for r in group) / len(group),
            "rougeL": sum(rouge(r, "rougeL") for r in group) / len(group)}
    return result


def evaluate(args):
    import dspy
    from pipeline import Correction, Detect, Locate
    if args.split == "test" and not args.final_test:
        raise ValueError("Test is held out: specify --final-test only after freezing the experiment")
    configure(args)
    correction = None if args.mode == "detection" else Correction()
    detector = dspy.ChainOfThought(Detect)
    if args.compiled:
        manifest = json.loads((Path(args.compiled) / "manifest.json").read_text())
        old = manifest["arguments"]
        for key in ("k", "no_retrieval", "model", "temperature", "max_tokens"):
            if old[key] != getattr(args, key):
                raise ValueError(f"Compiled experiment mismatch: {key}")
        if manifest["data_manifest_sha256"] != digest(Path(args.data) / "data_manifest.json"):
            raise ValueError("Compiled experiment used different prepared data")
        if correction is not None:
            correction.load(str(Path(args.compiled) / "correction.json"))
        if args.mode in ("pipeline", "detection"):
            detector.load(str(Path(args.compiled) / "detector.json"))
    locator = None if args.mode == "detection" else dspy.Predict(Locate)
    retriever = Retriever(Path(args.data) / "index", args.k)
    rows = select(read_prepared(args.data, args.split), args.limit, errors_only=args.mode == "oracle")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    records = []
    write_json(out / "manifest.json", run_manifest(args))
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            try:
                if args.mode == "detection":
                    result = predict_detection(r["text"], detector, retriever, args.no_retrieval)
                else:
                    # References/categories never reach inference.
                    inputs = {key: r[key] for key in ("text", "sentence_list")}
                    if args.mode == "oracle":
                        inputs["error_sentence_id"] = r["error_sentence_id"]
                        inputs["target_sentence"] = r["error_sentence"]
                    result = predict_one(inputs, correction, detector, locator, retriever,
                                         args.mode, args.no_retrieval)
            except Exception as exc:
                # Retain failed examples in metric denominators, never silently skip.
                result = {"error_flag": -1, "status": "failed", "exception_type": type(exc).__name__}
                print(f"Prediction failed: {type(exc).__name__}: {exc}", flush=True)
                if args.mode != "detection":
                    result.update(error_sentence_id=-2, corrected_sentence="")
            result.update(text_id=r["text_id"], gold_error_flag=int(r["error_flag"]))
            if args.mode != "detection":
                result.update(reference=r["corrected_sentence"],
                              gold_error_sentence_id=int(r["error_sentence_id"]), error_type=r["error_type"])
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            records.append(result)
            print(f"{len(records)}/{len(rows)} {r['text_id']}: {result['status']}", flush=True)
    metrics = summarize(records, args.mode)
    write_json(out / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))
    if metrics["failed"]:
        raise RuntimeError(f"{metrics['failed']} predictions failed; inspect predictions.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--pmc", default="../data/PMC-Patients.csv")
    prep.add_argument("--out", default="artifacts/prepared")
    prep.add_argument("--revision", default="main")
    prep.add_argument("--cache-dir")
    prep.add_argument("--max-patients", type=int)
    prep.add_argument("--overlap-threshold", type=float, default=0.85)
    for name in ("compile", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="artifacts/prepared")
        p.add_argument("--out", required=True)
        p.add_argument("--model", default=os.environ.get("MS_LM_MODEL"))
        p.add_argument("--api-base", default=os.environ.get("MS_LM_API_BASE"))
        p.add_argument("--temperature", type=float, default=1.0)
        p.add_argument("--max-tokens", type=int, default=4096)
        p.add_argument("--k", type=int, default=3)
        p.add_argument("--no-retrieval", action="store_true")
        if name == "compile":
            p.add_argument("--train-limit", type=int)
            p.add_argument("--val-limit", type=int)
            p.add_argument("--demos", type=int, default=20)
            p.add_argument("--candidates", type=int, default=8)
            group = p.add_mutually_exclusive_group()
            group.add_argument("--with-detector", action="store_true")
            group.add_argument("--detector-only", action="store_true",
                               help="Optimize only detection; use both error and no-error examples")
        else:
            p.add_argument("--compiled")
            p.add_argument("--mode", choices=["oracle", "pipeline", "detection"], default="oracle")
            p.add_argument("--split", choices=["validation", "test"], default="validation")
            p.add_argument("--limit", type=int)
            p.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    for key in ("max_patients", "train_limit", "val_limit", "limit", "k", "demos", "candidates"):
        value = getattr(args, key, None)
        if value is not None and value < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if hasattr(args, "overlap_threshold") and not 0 < args.overlap_threshold <= 1:
        parser.error("--overlap-threshold must be in (0, 1]")
    {"prepare": prepare, "compile": compile_program, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
