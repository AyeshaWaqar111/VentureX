"""Evaluate only the launch decision dataset. Resume with the same command."""
import argparse
import csv
import json
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from uuid import uuid5

from filelock import FileLock
from langsmith import Client
from langsmith.utils import LangSmithNotFoundError

import evaluate as ev

CSV = ev.ROOT / "venturex_launch_decisions.csv"
DATASET = "venturex_launch_decisions_v1"
EXPERIMENT = "venturex-launch-decisions-v1"


def usage_calls(folder, tid):
    """Read actual provider usage from assessment callbacks, excluding judge calls."""
    with closing(sqlite3.connect((folder / "workspace.db").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        events = db.execute("""SELECT id,run_id,at,agent,event,detail FROM events
            WHERE thread_id=? AND event IN ('Model call','Token usage','Model error') ORDER BY id""",
            (tid,)).fetchall()
    pending, calls = {}, []
    for idx, rid, at, agent, event, detail in events:
        # Parallel agents can finish in any order. Match usage to the correct run and specialist.
        key = rid, agent
        if event == "Model call":
            if key in pending:
                raise ev.PipelineError("Missing token usage from " + agent)
            pending[key] = (detail, at)
        elif event == "Model error":
            pending.pop(key, None)
        else:
            model, start = pending.pop(key)
            # Activity saves counts as "100 input · 25 output".
            parts = detail.split()
            inp = int(parts[0])
            out = int(parts[-2])
            if inp <= 0 or out <= 0:
                raise ev.PipelineError("Missing provider tokens for " + agent)
            calls.append(dict(idx=idx, agent=agent, model=model, start=start, end=at, rid=rid,
                              usage=dict(input_tokens=inp, output_tokens=out, total_tokens=inp+out)))
    if not calls or pending:
        raise ev.PipelineError("Incomplete usage records. No estimated counts were substituted.")
    return calls


def stamp(dt, uid):
    """Build the time and ID string LangSmith uses to order related runs."""
    return dt.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + str(uid)


def ensure_run(client, existing=None, **kwargs):
    """Create a run only if it is missing, so resuming avoids duplicate uploads."""
    if existing is not None:
        if kwargs["id"] not in existing:
            client.create_run(**kwargs)
        return
    try:
        client.read_run(kwargs["id"])
    except LangSmithNotFoundError:
        client.create_run(**kwargs)


def publish_usage(client, experiment, example_id, inputs, data, path, *, source_folder=None, existing=None):
    """Publish one child run per model call and compare LangSmith totals with saved usage."""
    pred = data["prediction"]
    calls = usage_calls(source_folder or path.parent, pred["thread"])
    totals = {key: sum(c["usage"][key] for c in calls) for key in calls[0]["usage"]}
    root = uuid5(experiment.id, str(example_id))
    start = datetime.fromisoformat(data["start"])
    order = stamp(start, root)
    if not data.get("uploaded"):
        ensure_run(client, existing, id=root, trace_id=root, dotted_order=order, reference_example_id=example_id,
                   name="VentureX launch assessment", run_type="chain", project_name=experiment.name,
                   inputs=inputs, outputs={"answer": pred["answer"]}, start_time=start,
                   end_time=datetime.fromisoformat(data["end"]),
                   extra={"metadata": {"source_trace": pred["trace"], "thread_id": pred["thread"],
                                       "status": pred["status"], "assessment_tokens": totals,
                                       **data.get("provenance", {})}})
        data["uploaded"] = str(root)
        ev.save(path, data)
    # Each model call becomes a child of the assessment so LangSmith can sum its tokens.
    for call in calls:
        uid = uuid5(root, str(call["idx"]))
        if str(uid) in data.get("children", []):
            continue
        began = max(start, datetime.fromisoformat(call["start"]))
        end = max(began, datetime.fromisoformat(call["end"]))
        ensure_run(client, existing, id=uid, trace_id=root, parent_run_id=root,
                   dotted_order=order+"."+stamp(began, uid), project_name=experiment.name,
                   name=call["agent"]+" model usage", run_type="llm",
                   inputs={"agent":call["agent"], "source_trace":call["rid"]},
                   outputs={"usage_metadata":call["usage"]}, start_time=began, end_time=end,
                   extra={"metadata":{"ls_model_name":call["model"],"ls_provider":"omniroute",
                                      "usage_metadata":call["usage"]}})
        data.setdefault("children", []).append(str(uid))
        ev.save(path, data)
    remote = None
    for delay in (1, 2, 4, 8, 12):
        time.sleep(delay)
        try:
            run = client.read_run(root)
        except LangSmithNotFoundError:
            continue  # The new parent run may still be indexing.
        remote = dict(input_tokens=run.prompt_tokens, output_tokens=run.completion_tokens, total_tokens=run.total_tokens)
        if remote == totals:
            data["tokens"] = remote
            ev.save(path, data)
            return
    raise ev.PipelineError(f"Token reconciliation pending. Remote {remote}, local {totals}")


def process(i, case, base, client, experiment, example, route, allow_fallback=False):
    """Resume one launch assessment, publish its token counts and confirm the judge’s grade."""
    inputs, ref, brief = case
    folder = base / f"case-{i:02}"
    folder.mkdir(exist_ok=True)
    path = folder / "result.json"
    data = ev.read(path) or dict(start=ev.now(), reference=ref, example_id=str(example))
    assert data["example_id"] == str(example)
    if data.get("verified"):
        return
    data.pop("error", None)
    try:
        if not data.get("prediction"):
            print(i, "Assessing", flush=True)
            ev.save(path, data)
            data["prediction"] = ev.predict(folder, brief)
            data["end"] = ev.now()
            ev.save(path, data)
        if not data.get("tokens"):
            print(i, "Checking token counts", flush=True)
            publish_usage(client, experiment, example, inputs, data, path)
        print(i, data["tokens"], flush=True)
        if not data.get("grade"):
            selected = route
            try:
                grade = ev.judge(inputs, ref, data["prediction"]["answer"], route)
            except Exception as exc:
                if getattr(exc, "status_code", None) != 429:
                    raise
                wait = getattr(getattr(exc, "response", None), "headers", {}).get("retry-after")
                print(i, "Judge rate limited, retry-after:", wait, flush=True)
                selected = ev.model_names()[1]
                if not allow_fallback or selected == route:
                    raise
                print(i, "Using configured fallback judge", selected, flush=True)
                grade = ev.judge(inputs, ref, data["prediction"]["answer"], selected)
                grade["comment"] = f"Fallback judge ({selected}). " + grade["comment"]
            data.update(grade=grade, judge=selected)
            ev.save(path, data)
        ev.publish(client, experiment, example, inputs, data, path, data.get("judge", route))
        print(i, "Verified", data["grade"]["score"], flush=True)
    except Exception as exc:
        data["error"] = str(exc) if isinstance(exc, ev.PipelineError) else ev.public_error(exc)
        ev.save(path, data)
        print(i, "Pending", data["error"], flush=True)


def export_results(base, cases):
    """Export only a complete experiment with verified grades and provider usage."""
    rows = []
    for i, (inputs, _, _) in enumerate(cases, 1):
        folder = base / f"case-{i:02}"
        result = ev.read(folder / "result.json")
        if not result.get("verified") or not result.get("tokens"):
            raise ev.PipelineError(f"Case {i} is still pending")
        prediction = result["prediction"]
        with closing(sqlite3.connect((folder / "workspace.db").resolve().as_uri() + "?mode=ro", uri=True)) as db:
            risk = db.execute("SELECT detail FROM events WHERE thread_id=? AND agent='risk' "
                              "AND event='Output' ORDER BY id DESC LIMIT 1", (prediction["thread"],)).fetchone()
        card = json.loads(risk[0]).get("scorecard", {}) if risk else {}
        rows.append(dict(case=i, idea=inputs["idea_description"], reference=result["reference"],
                         status=prediction["status"], classification=card.get("classification"),
                         feasibility=card.get("overall"), correctness=result["grade"]["score"],
                         **result["tokens"], judge=result.get("judge", os.getenv("EVAL_JUDGE_MODEL") or ev.model_names()[0]),
                         judge_comment=result["grade"]["comment"],
                         experiment_run=result["uploaded"]))
    output = ev.ROOT / "venturex_launch_results.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Exported", output)


def main():
    """Handle local status and export requests or run pending launch assessments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--allow-judge-fallback", action="store_true",
                        help="On judge HTTP 429 only, allow the configured fallback and label its grade")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--export", action="store_true", help="Export verified results locally without network calls")
    args = parser.parse_args()
    cases = ev.load_cases(CSV)
    route = os.getenv("EVAL_JUDGE_MODEL") or ev.model_names()[0]
    digest = ev.experiment_digest(DATASET, EXPERIMENT, route, cases)
    base = ev.DATA_DIR / "evaluations" / digest
    print(DATASET, digest, flush=True)
    if args.export:
        return export_results(base, cases)
    if args.status:
        return ev.summary(base, len(cases))
    base.mkdir(parents=True, exist_ok=True)
    with FileLock(base / "evaluation.lock", timeout=0):
        client = Client(api_key=os.getenv("LANGSMITH_API_KEY_FOR_EVAL") or os.environ["LANGSMITH_API_KEY"],
                        auto_batch_tracing=False, timeout_ms=30000)
        exp, examples = ev.get_experiment(client, cases, DATASET, EXPERIMENT + "-" + digest)
        print(exp.url, exp.reference_dataset_id, exp.id, flush=True)
        identity = base / "experiment.json"
        if identity.exists() and ev.read(identity)["project"] != str(exp.id):
            raise ValueError("Remote experiment changed.")
        # Pin the populated server snapshot. The local run clock can precede example creation.
        if not exp.metadata.get("dataset_version"):
            snapshot = list(client.list_examples(dataset_id=exp.reference_dataset_id))
            if {item.id for item in snapshot} != set(examples):
                raise ValueError("Dataset examples changed before the experiment could be pinned.")
            version = max(item.modified_at for item in snapshot).isoformat()
            client.update_project(exp.id, metadata={**exp.metadata, "dataset_version": version})
        ev.save(identity, dict(project=str(exp.id), name=exp.name, dataset=str(exp.reference_dataset_id)))
        pending = []
        for number in range(1, len(cases) + 1):
            result = ev.read(base / f"case-{number:02}" / "result.json")
            if not result.get("verified"):
                pending.append(number)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            tasks = []
            for number in pending[:args.limit]:
                index = number - 1
                task = pool.submit(
                    process, number, cases[index], base, client, exp, examples[index],
                    route, args.allow_judge_fallback,
                )
                tasks.append(task)
            for task in tasks:
                task.result()
        if ev.summary(base, len(cases)) and not exp.end_time:
            client.update_project(exp.id, end_time=datetime.now(timezone.utc))


if __name__ == "__main__":
    main()
