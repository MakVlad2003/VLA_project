"""Publish the durable, allowlisted metric journal to Comet. No code or asset capture."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
import threading
import json
import os
from pathlib import Path
import time

import requests

WORKSPACE = "makvlad2003"
PROJECT = "vla-project"
API_URL = "https://www.comet.com/api/rest/v2/"


def post(session, method, values):
    response = session.post(API_URL + "write/experiment/" + method, json=values,
                            timeout=(2, 8), allow_redirects=False)
    response.raise_for_status()
    if response.status_code != 200:
        raise RuntimeError("unacknowledged Comet write")
    return response.json()


clients = threading.local()


def connect():
    session = requests.Session()
    # Direct TLS to the Comet origin. Do not query netrc or the cluster proxy for each scalar.
    session.trust_env = False
    session.headers["Authorization"] = Path("keys/.key_comet_ml").read_text().strip()
    return session


def recorded(session, key, point):
    # One writer replays each journal in order. A lost acknowledgement normally
    # concerns the latest value, even when the full series is too slow to read.
    result = session.get(API_URL + "experiment/metrics/summary", timeout=(4, 15),
                         headers={"Connection": "close"},
                         params={"experimentKey": key})
    result.raise_for_status()
    name = point["metricName"]
    latest = next((v for v in result.json()["values"] if v["name"] == name), None)
    if latest is None or latest["timestampCurrent"] < point["timestamp"]:
        return False
    if (latest["timestampCurrent"], latest["stepCurrent"]) == (point["timestamp"], point["step"]):
        value = latest["valueCurrent"]
    else:
        # A restored cursor can lag the server by more than one point.
        result = session.get(API_URL + "experiment/metrics/get-metric", timeout=(4, 25),
                             params={"experimentKey": key, "metricName": name})
        result.raise_for_status()
        value = next((item["metricValue"] for item in result.json()["metrics"]
                      if (item["timestamp"], item["step"]) == (point["timestamp"], point["step"])), None)
        if value is None:
            return False
    if not math.isclose(float(value), point["metricValue"], rel_tol=1e-6):
        raise ValueError(f"metric conflict: {name} at step {point['step']}")
    return True


def send(key, method, point, check_first):
    if not hasattr(clients, "session"):
        clients.session = connect()
    session = clients.session
    for attempt in range(8):
        try:
            if method == "metric" and (attempt or check_first) and recorded(session, key, point):
                return
            post(session, method, {"experimentKey": key, **point})
            return
        except requests.RequestException:
            if attempt == 7:
                raise
            time.sleep(1)


def publish(path, session, pool):
    keyfile = path / "comet.id"
    if not keyfile.exists():
        result = post(session, "create", {
            "workspaceName": WORKSPACE, "projectName": PROJECT,
            "experimentName": path.parent.name + "-" + path.name,
        })
        with keyfile.open("x") as out:
            print(result["experimentKey"], file=out)
    key = keyfile.read_text().strip()
    print(f"https://www.comet.com/{WORKSPACE}/{PROJECT}/{key}", flush=True)
    metadata = session.get(API_URL + "experiment/metadata", params={"experimentKey": key},
                           timeout=(2, 8))
    metadata.raise_for_status()
    info = metadata.json()
    if info["workspaceName"] != WORKSPACE or info["projectName"] != PROJECT:
        raise ValueError("unexpected project")
    journal = path / "metrics.jsonl"
    cursor = path / "comet.offset"
    offset = int(cursor.read_text()) if cursor.is_file() else 0
    first = True
    while True:
        if not journal.exists():
            time.sleep(3)
            continue
        with journal.open("rb") as stream:
            stream.seek(offset)
            line = stream.readline()
            if not line.endswith(b"\n"):
                if not line and (path / "test.json").exists():
                    print("fully synced")
                    return
                time.sleep(3)
                continue
            row = json.loads(line)
            if "parameters" in row:
                points = (("parameter", {"parameterName": k, "parameterValue": v})
                          for k, v in row["parameters"].items())
            else:
                # The raw REST API uses Unix milliseconds, as in the training journal.
                points = (("metric", {"metricName": k, "metricValue": v, "epoch": row["epoch"],
                                      "step": row["step"], "timestamp": row["timestamp"]})
                          for k, v in row["metrics"].items())
            tasks = [pool.submit(send, key, method, point, first) for method, point in points]
            for task in tasks:
                task.result()
            first = False
            offset = stream.tell()
            tmp = cursor.with_suffix(".tmp")
            tmp.write_text(str(offset))
            tmp.replace(cursor)
            print("synced", offset, row.get("step", "settings"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    folder = parser.parse_args().path.resolve(strict=True)
    os.umask(0o077)
    with (folder / "comet.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                with connect() as session, ThreadPoolExecutor(max_workers=4) as pool:
                    publish(folder, session, pool)
                break
            except requests.RequestException as exc:
                print("upload interrupted", type(exc).__name__, "retrying after 5 seconds", flush=True)
                time.sleep(5)
