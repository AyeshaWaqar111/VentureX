"""Evaluate scope vs commercial rejection on ten verified VentureX assessments.

This is a replay. The source predictions, original judge scores, durations and
provider token counts are reused. decision_match checks the reference decision.
"""
import csv
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from uuid import UUID, uuid5

from filelock import FileLock
from langsmith import Client
from langsmith.utils import LangSmithNotFoundError

import evaluate as ev
from evaluate_launch import publish_usage

NAME = "venturex_mixed_decisions_v1"
PROJECT = "venturex-mixed-decisions-replay-v1"
BASE = ev.DATA_DIR / "evaluations" / NAME
CSV = ev.ROOT / "venturex_mixed_decisions.csv"
# These folder names identify the saved launch and original experiments.
LAUNCH = "6f5a6ba20051a080"
ORIGINAL = "3586138167fd140c"
SCOPE = "Reject - outside scope"
BUSINESS = "Reject - not feasible"
CONTROL = "Conditional or feasible"
HOLD = "Hold launch pending a paid test"
BANDS = {"Not feasible": BUSINESS, "Conditionally feasible": "Conditional", "Feasible": "Feasible"}


def decision(prediction):
    """Classify by the recorded assessment only, never by its reference."""
    answer = prediction["answer"]
    if prediction["status"] == "Outside scope":
        return SCOPE, None, SCOPE + ". " + answer.removeprefix("Outside scope. ")
    if prediction["status"] != "Complete":
        raise ValueError("A partial report cannot be treated as a rejection")
    fields = {}
    for line in answer.splitlines():
        if line.startswith("**") and "** · " in line:
            key, value = line[2:].split("** · ", 1)
            fields.setdefault(key, value)
    label = BANDS[fields["Classification"]]
    score = float(fields["Overall score"])
    title = f"{label} ({score:g}/100). In scope."
    return label, score, title + "\n\n" + answer.partition("\n")[2].lstrip()


def expected_decision(reference):
    """Map explicit reference instructions without consulting the prediction."""
    if reference.startswith("Reject at scope"):
        return SCOPE
    if "Positive control." in reference:
        return CONTROL
    if re.search(r"\bhold (?:the )?launch\b", reference, re.I):
        return HOLD
    if re.search(r"\bno launch\b", reference, re.I):
        return BUSINESS
    raise ValueError("Unrecognized decision reference")


def matches(expected, actual, report=""):
    """Compare the decision with the reference, including explicit requests to delay launch."""
    if expected == HOLD:
        # A hold is a recommendation, not a numerical feasibility band.
        if actual not in BANDS.values():
            return False
        brief = report.split("\n## ", 2)
        if len(brief) < 2 or not brief[1].startswith("Decision brief"):
            return False
        summary = re.search(r"^\*\*Summary\*\* · (.+)$", brief[1], re.M)
        steps = re.search(r"^\*\*Recommended next steps\*\*\s*(.*?)(?=^\*\*|\Z)", brief[1], re.M | re.S)
        if not summary or not steps:
            return False
        hold = re.match(r"(?:Decision:\s*)?(?:do not launch|(?:hold|pause|defer) (?:the )?launch)\b",
                        summary[1], re.I)
        paid_test = any(
            re.search(r"\b(ask|request|secure|run|offer|test|conduct|obtain)\b.*\bpaid\b.{0,50}\b(pilot|trial|test)\b", line, re.I)
            and not re.search(r"\b(not|never|avoid|skip|without)\b", line, re.I)
            for line in steps[1].splitlines()
        )
        return bool(hold and paid_test)
    if expected == CONTROL:
        return actual in ("Conditional", "Feasible")
    return expected == actual


def prepare():
    """Combine eight launch cases and two scope rejections with their saved assessments."""
    with (ev.ROOT / "venturex_launch_decisions.csv").open(encoding="utf-8-sig", newline="") as f:
        launch = list(csv.DictReader(f))
    with (ev.ROOT / "langsmith_evaluation.csv").open(encoding="utf-8-sig", newline="") as f:
        original = list(csv.DictReader(f))
    if len(launch) != 8 or len(original) != 10:
        raise ValueError("Source CSV changed")
    # The last two original cases cover an unsupported city and a consumer product.
    rows = launch + original[8:10]
    with CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cases = ev.load_cases(CSV)
    sources = []
    for i, (inputs, ref, _) in enumerate(cases, 1):
        experiment = LAUNCH if i <= 8 else ORIGINAL
        folder = ev.DATA_DIR / "evaluations" / experiment / f"case-{i:02}"
        old = ev.read(folder / "result.json")
        if not old.get("verified") or old["reference"] != ref:
            raise ValueError(f"Unverified source for case {i}")
        expected = expected_decision(ref)
        label, score, text = decision(old["prediction"])
        sources.append((folder, old, expected, label, score, text))
    return cases, sources


def check_source(client, inputs, old):
    """Confirm the original LangSmith example still matches the local inputs and reference."""
    original = client.read_example(example_id=UUID(old["example_id"]))
    if ev.canonical({**dict.fromkeys(ev.NUMBERS.values()), **original.inputs}) != ev.canonical(inputs):
        raise ValueError("Source inputs do not match")
    if original.outputs.get(ev.REFERENCE) != old["reference"]:
        raise ValueError("Reference changed")


def publish_case(client, exp, ex, i, case, source, existing):
    """Replay the original grade and usage, then check the decision against the reference."""
    folder, old, expected, label, score, text = source
    inputs, ref, _ = case
    dest = BASE / f"case-{i:02}"
    dest.mkdir(exist_ok=True)
    path = dest / "result.json"
    data = ev.read(path)
    if not data:
        prediction = old["prediction"].copy()
        prediction["answer"] = text
        data = {
            "start": old["start"],
            "end": old["end"],
            "example_id": str(ex),
            "prediction": prediction,
            "reference": ref,
            "grade": {
                "score": old["grade"]["score"],
                "comment": "Original LLM judge (replay). " + old["grade"]["comment"],
            },
            "provenance": {
                "replay": True,
                "source_run": old["uploaded"],
                "original_feedback": old["verified"],
            },
        }
    if data["example_id"] != str(ex) or data["prediction"]["answer"] != text:
        raise ValueError("Replay identity changed")
    if not data.get("tokens"):
        publish_usage(client, exp, ex, inputs, data, path, source_folder=folder, existing=existing)
    if not data.get("verified"):
        judge_route = old.get("judge", "omniroute:cx/gpt-5.6-terra")
        ev.publish(client, exp, ex, inputs, data, path, judge_route)
    run = UUID(data["uploaded"])
    feedback = uuid5(run, "decision_match")
    # A match earns 1 and a mismatch earns 0. The original LLM grade stays separate.
    match = int(matches(expected,label,text))
    try:
        client.read_feedback(feedback)
    except LangSmithNotFoundError:
        client.create_feedback(run_id=run,session_id=exp.id,key="decision_match",score=match,
            feedback_id=feedback,comment=f"Expected {expected}. Actual classification: {label}.",
            source_info={"evaluator":"scope-and-feasibility-classification"})
    recorded = client.read_feedback(feedback)
    if recorded.run_id != run or recorded.score != match:
        raise ValueError("Decision feedback mismatch")
    print(i,label,score,match,flush=True)
    return dict(case=i,idea=inputs["idea_description"],expected=expected,decision=label,
                feasibility=score,decision_match=match,original_judge_score=data["grade"]["score"],
                **data["tokens"],answer=text,experiment_run=str(run))


def main():
    """Check all source examples, publish the replay and write the mixed results CSV."""
    cases, sources = prepare()
    api_key = os.getenv("LANGSMITH_API_KEY_FOR_EVAL") or os.environ["LANGSMITH_API_KEY"]
    client = Client(api_key=api_key, auto_batch_tracing=False, timeout_ms=30000)

    # Check the source examples before publishing any rows.
    with ThreadPoolExecutor(max_workers=3) as pool:
        checks = []
        for case, source in zip(cases, sources):
            inputs = case[0]
            original = source[1]
            checks.append(pool.submit(check_source, client, inputs, original))
        for check in checks:
            check.result()

    exp, examples = ev.get_experiment(client, cases, NAME, PROJECT)
    print(exp.url, exp.reference_dataset_id, flush=True)
    snapshot = list(client.list_examples(dataset_id=exp.reference_dataset_id))
    if set(examples) != {item.id for item in snapshot}:
        raise ValueError("Unexpected dataset contents")
    if not exp.metadata.get("dataset_version"):
        version = max(example.modified_at for example in snapshot).isoformat()
        client.update_project(
            exp.id,
            metadata={"dataset_version": version, "replay": True},
            description=(
                "Mixed scope and feasibility review. Original LLM grades and token usage replayed. "
                "decision_match checks scope, classification or an explicit launch hold and paid test "
                "as requested by the reference."
            ),
        )

    existing = {run.id for run in client.list_runs(project_id=exp.id, select=["id"])}
    rows = []
    for number, example in enumerate(examples, 1):
        index = number - 1
        row = publish_case(client, exp, example, number, cases[index], sources[index], existing)
        rows.append(row)

    output = ev.ROOT / "venturex_mixed_results.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not exp.end_time:
        client.update_project(exp.id, end_time=datetime.now(timezone.utc))
    matches_count = sum(row["decision_match"] for row in rows)
    print("Decision matches", matches_count, "/", len(rows))


if __name__ == "__main__":
    BASE.mkdir(parents=True, exist_ok=True)
    with FileLock(BASE / "evaluation.lock", timeout=0):
        main()
