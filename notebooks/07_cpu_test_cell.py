# Paste this entire file into one Google Colab cell on a CPU runtime.
from collections import defaultdict
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
import zipfile

BASE = Path("/content/drive/MyDrive/NeuralMachineTranslation")
SEEDS = (42, 13, 2024)
PRIMARY = ("A1", "A2", "B1_right")
SYSTEMS = (*PRIMARY, "B2_stanza_proj")
BATCH_SIZE = 4
SHARD_SIZE = 32
BOOTSTRAP_SAMPLES = 1000


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def csv_report(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mounted_path(base, recorded):
    _, project, suffix = recorded.partition("/NeuralMachineTranslation/")
    return base / suffix if project else Path(recorded)


def checkpoint_ready(base, row):
    initial = mounted_path(base, row["initialization"])
    return initial.is_dir() and (
        row["arm"] == "A1" or mounted_path(base, row["checkpoint"]).is_file()
    )


def recover_dev_roster(base):
    # These weights were chosen in the completed Phase 6 dev pilot.
    chosen = {"B1_right": 0.3, "B2_stanza_proj": 0.3}
    phase6_reports = base / "reports/phase6/full"
    run_folders = [path for phase in ("phase6", "phase7")
                   if (path := base / "runs" / phase / "full").is_dir()]
    if not run_folders:
        raise FileNotFoundError(f"No full training run folders are visible under {base / 'runs'}.")
    documented = {}
    for name in ("phase6_confirm.json", "phase6_pilot.json"):
        path = phase6_reports / name
        if not path.is_file():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["smoke"]:
            continue
        if report["chosen_weights"] != chosen:
            raise ValueError(f"{path} disagrees with the locked Phase 6 dev weights.")
        for row in report["results"]:
            if row["selected"]:
                documented.setdefault((row["seed"], row["arm"]), row)

    finished = defaultdict(list)
    for folder in run_folders:
        for path in sorted(folder.rglob("result.json")):
            if not path.parent.name.startswith(tuple(f"{arm}_seed" for arm in SYSTEMS[1:])):
                continue
            result = json.loads(path.read_text(encoding="utf-8"))
            settings = result["settings"]
            seed, arm = settings.get("seed"), settings.get("arm")
            if seed not in SEEDS or arm not in SYSTEMS[1:]:
                continue
            expected = dict(weight=chosen.get(arm, 0.0), steps=400, smoke=False,
                            lr=1e-5, micro=8, accum=4)
            if all(settings.get(key) == value for key, value in expected.items()):
                finished[seed, arm].append(path.with_name("model.pt"))

    roster = []
    for seed in SEEDS:
        a1 = base / "runs/phase2" / f"A1_opus-mt-ar-en_e30_lr5e-05_seed{seed}" / "best"
        baseline = dict(seed=seed, arm="A1", weight=0.0, steps=0,
                        checkpoint=str(a1), initialization=str(a1))
        roster.append(baseline)
        for arm in SYSTEMS[1:]:
            weight = chosen.get(arm, 0.0)
            known = documented.get((seed, arm))
            if known and checkpoint_ready(base, known):
                roster.append(known)
                continue
            candidates = [
                dict(seed=seed, arm=arm, weight=weight, steps=400,
                     checkpoint=str(final), initialization=str(a1))
                for final in finished[seed, arm]
            ]
            available = [row for row in candidates if checkpoint_ready(base, row)]
            if len(available) > 1:
                paths = "\n".join(row["checkpoint"] for row in available)
                print(f"Could not choose among multiple finished runs for {arm} seed {seed}:\n{paths}")
                continue
            if available:
                roster.append(available[0])
            elif known:
                roster.append(known)
            elif len(candidates) == 1:
                roster.append(candidates[0])

    print("Recovered evaluation roster from saved runs under", ", ".join(map(str, run_folders)),
          flush=True)
    return dict(smoke=False, chosen=chosen, roster=roster, source="saved_training_runs")


def load_dev_roster(base):
    path = base / "reports/phase7/full/dev_run_manifest.json"
    if path.is_file():
        return dict(json.loads(path.read_text(encoding="utf-8")), source=str(path))
    print(f"Phase 7 manifest absent at {path}. Checking saved Phase 6 and Phase 7 runs.", flush=True)
    return recover_dev_roster(base)


def select_checkpoints(base, manifest):
    if manifest["smoke"]:
        raise ValueError("Use the full Phase 7 dev manifest.")
    roster = {}
    for row in manifest["roster"]:
        key = row["seed"], row["arm"]
        if key[0] in SEEDS and key[1] in SYSTEMS:
            if key in roster:
                raise ValueError(f"Duplicate checkpoint for {key}.")
            roster[key] = row
    chosen = manifest["chosen"]
    available, missing = [], []
    for seed in SEEDS:
        for arm in SYSTEMS:
            row = roster.get((seed, arm))
            if row is None:
                missing.append(dict(seed=seed, arm=arm, reason="No matching finished run was found on the mounted Drive"))
                continue
            if row["steps"] != (0 if arm == "A1" else 400) or row["weight"] != chosen.get(arm, 0):
                raise ValueError(f"{arm} seed {seed} disagrees with the locked dev settings.")
            initial = mounted_path(base, row["initialization"])
            final = mounted_path(base, row["checkpoint"])
            if not checkpoint_ready(base, row):
                absent = initial if not initial.is_dir() else final
                missing.append(dict(seed=seed, arm=arm, reason=f"Unavailable checkpoint: {absent}"))
                continue
            available.append(dict(row, checkpoint=str(final), initialization=str(initial)))
    found = {(row["seed"], row["arm"]) for row in available}
    matched_seeds = [seed for seed in SEEDS if all((seed, arm) in found for arm in PRIMARY)]
    if not matched_seeds:
        raise FileNotFoundError(f"No seed has a complete A1/A2/B1 comparison. Missing runs: {missing}")
    return [row for row in available if row["seed"] in matched_seeds], missing


def file_stamp(path):
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def prediction_folder(cache, row, test_id):
    initial = Path(row["initialization"])
    files = sorted(p for p in initial.iterdir() if p.is_file())
    if not any(p.name.endswith((".safetensors", ".bin")) for p in files):
        raise FileNotFoundError(f"No base weights in {initial}.")
    signature = dict(
        test=test_id, device="cpu", precision="float32", beams=4,
        max_length=64, batch=BATCH_SIZE, shard=SHARD_SIZE, torch=str(torch.__version__),
        transformers=importlib.metadata.version("transformers"),
        initial=[file_stamp(p) for p in files],
        final=file_stamp(Path(row["checkpoint"])) if row["arm"] != "A1" else None,
    )
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    folder = cache / f"{row['arm']}_seed{row['seed']}_{digest}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_model(row):
    initial = row["initialization"]
    tokenizer = AutoTokenizer.from_pretrained(initial, local_files_only=True)
    model = MarianMTModel.from_pretrained(initial, local_files_only=True)
    if row["arm"] != "A1":
        state = torch.load(row["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    return model.float().eval(), tokenizer


def decode_shard(model, tokenizer, rows):
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]["darija"]))
    hypotheses = [""] * len(rows)
    with torch.inference_mode():
        for start in range(0, len(order), BATCH_SIZE):
            indexes = order[start:start + BATCH_SIZE]
            inputs = tokenizer([rows[i]["darija"] for i in indexes], padding=True,
                               truncation=True, max_length=64, return_tensors="pt")
            output = model.generate(**inputs, num_beams=4, max_new_tokens=64)
            for i, text in zip(indexes, tokenizer.batch_decode(output, skip_special_tokens=True)):
                hypotheses[i] = text.strip()
    return hypotheses


def evaluate_system(cache, row, test, test_id):
    folder = prediction_folder(cache, row, test_id)
    label = f"{row['arm']} seed {row['seed']}"
    model = tokenizer = None
    out = []
    for start in range(0, len(test), SHARD_SIZE):
        rows = test[start:start + SHARD_SIZE]
        ids = [entry["id"] for entry in rows]
        path = folder / f"shard_{start:05d}.json"
        if path.is_file():
            shard = json.loads(path.read_text(encoding="utf-8"))
            if shard["ids"] != ids or len(shard["hypotheses"]) != len(ids):
                raise ValueError(f"Cached predictions disagree with the test rows in {path}.")
        else:
            if model is None:
                model, tokenizer = load_model(row)
            shard = dict(ids=ids, hypotheses=decode_shard(model, tokenizer, rows))
            write_json(path, shard)
            print(f"{label} | {start + len(rows)}/{len(test)} test translations saved", flush=True)
        out.extend(shard["hypotheses"])
    if model is None:
        print(f"Loaded all {len(out)} translations for {label}", flush=True)
    return out


def metric_set():
    return {"BLEU": BLEU(lowercase=True), "chrF++": CHRF(word_order=2, lowercase=True)}


def paired_comparisons(predictions, references):
    rows = []
    for seed, hypotheses in predictions.items():
        for baseline, candidates in (("A1", ("A2",)), ("A2", ("B1_right", "B2_stanza_proj"))):
            targets = [arm for arm in candidates if arm in hypotheses]
            test = PairedTest(
                named_systems=[(arm, hypotheses[arm]) for arm in (baseline, *targets)],
                metrics=metric_set(), references=[references], test_type="bs",
                n_samples=BOOTSTRAP_SAMPLES, n_jobs=1,
            )
            _, result = test()
            for metric, result_key in (("BLEU", "BLEU"), ("chrF++", "chrF2++")):
                base, *others = result[result_key]
                for arm, other in zip(targets, others):
                    rows.append(dict(seed=seed, baseline=baseline, arm=arm, metric=metric,
                                     baseline_score=float(base.score), score=float(other.score),
                                     delta=float(other.score - base.score), p_value=float(other.p_value)))
    families = defaultdict(list)
    for row in rows:
        families[row["seed"], row["metric"]].append(row)
    for comparisons in families.values():
        adjusted = 0.0
        for i, row in enumerate(sorted(comparisons, key=lambda item: item["p_value"])):
            adjusted = max(adjusted, min(1.0, (len(comparisons) - i) * row["p_value"]))
            row["p_holm"] = adjusted
    return rows


def main(base):
    manifest = load_dev_roster(base)
    available, missing = select_checkpoints(base, manifest)
    for row in missing:
        print(f"Unavailable {row['arm']} seed {row['seed']} | {row['reason']}")
    matched_seeds = sorted({row["seed"] for row in available})
    print("Matched A1/A2/B1 test seeds:", matched_seeds, flush=True)
    test_bytes = (base / "data/test.jsonl").read_bytes()
    test = [json.loads(line) for line in test_bytes.splitlines() if line.strip()]
    if not test or len({row["id"] for row in test}) != len(test):
        raise ValueError("The test split is empty or has duplicate IDs.")
    test_id = hashlib.sha256(test_bytes).hexdigest()
    references = [row["english"] for row in test]
    reports = base / "reports/phase7/cpu_main"
    reports.mkdir(parents=True, exist_ok=True)
    cache = base / "runs/phase7/cpu_main"
    predictions = defaultdict(dict)
    per_seed = []
    metrics = metric_set()
    for row in available:
        arm, seed = row["arm"], row["seed"]
        hypotheses = evaluate_system(cache, row, test, test_id)
        predictions[seed][arm] = hypotheses
        per_seed.append(dict(seed=seed, arm=arm, weight=row["weight"],
                             chrf=metrics["chrF++"].corpus_score(hypotheses, [references]).score,
                             bleu=metrics["BLEU"].corpus_score(hypotheses, [references]).score))
    comparisons = paired_comparisons(predictions, references)
    aggregate = []
    for arm in SYSTEMS:
        group = [row for row in per_seed if row["arm"] == arm]
        if not group:
            continue
        paired = [row for row in comparisons if row["arm"] == arm and row["baseline"] == "A2"]
        record = dict(arm=arm, n_seeds=len(group), seeds=",".join(str(row["seed"]) for row in group))
        for column, metric in (("chrf", "chrF++"), ("bleu", "BLEU")):
            values = [row[column] for row in group]
            deltas = [row["delta"] for row in paired if row["metric"] == metric]
            record[column] = mean(values)
            record[f"{column}_seed_sd"] = stdev(values) if len(values) > 1 else None
            record[f"delta_{column}_a2"] = mean(deltas) if deltas else None
        aggregate.append(record)
        print(f"{arm:14s} | {len(group)} seeds | chrF++ {record['chrf']:.3f} | BLEU {record['bleu']:.3f}")
    csv_report(reports / "test_per_seed.csv", per_seed)
    csv_report(reports / "test_summary.csv", aggregate)
    csv_report(reports / "test_paired_bootstrap.csv", comparisons)
    write_json(reports / "phase7_cpu_test.json", dict(
        test_rows=len(test), device="cpu", precision="float32", beam=4,
        chosen=manifest["chosen"], roster_source=manifest["source"],
        matched_seeds=matched_seeds,
        excluded_seeds=[seed for seed in SEEDS if seed not in matched_seeds],
        missing=missing, roster=available, summary=aggregate,
        bootstrap_samples=BOOTSTRAP_SAMPLES, p_adjustment="Holm within seed and metric",
    ))
    names = ("test_per_seed.csv", "test_summary.csv", "test_paired_bootstrap.csv", "phase7_cpu_test.json")
    with zipfile.ZipFile(reports / "phase7_cpu_outputs.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(reports / name, name)
    print("Final reports saved to", reports)


if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "pip", "-q", "install",
                    "transformers==4.54.0", "sentencepiece", "sacrebleu"], check=True)
    import torch
    from google.colab import drive
    from sacrebleu.metrics import BLEU, CHRF
    from sacrebleu.significance import PairedTest
    from transformers import AutoTokenizer, MarianMTModel

    drive.mount("/content/drive")
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    main(BASE)
