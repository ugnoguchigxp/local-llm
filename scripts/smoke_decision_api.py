#!/usr/bin/env python3
"""Live model check: English Needle gates availability; Japanese results are measured separately."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def main():
    load_dotenv(ROOT / ".env", override=False)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-url",
        default=f"http://127.0.0.1:{os.getenv('GEMMA4_API_PORT', '44448')}",
    )
    parser.add_argument(
        "--direct", action="store_true", help="Use the decision API directly"
    )
    parser.add_argument("--needle-base-url", default="http://127.0.0.1:44531")
    parser.add_argument(
        "--output", type=Path, default=ROOT / ".debug/decisions-smoke.json"
    )
    args = parser.parse_args()
    tools = json.loads((ROOT / "decisions/stickman-tools.json").read_text())
    questions = {
        "action": {
            "type": "choice",
            "instructions": "指示に合った棒人間の動作を選んでください。",
            "criteria": {
                "left": "左に移動する",
                "right": "右に移動する",
                "jump": "ジャンプする",
                "stop": "停止する",
            },
        }
    }
    japanese = [
        ("左に移動して", "left"),
        ("右に移動して", "right"),
        ("ジャンプして", "jump"),
        ("止まって", "stop"),
    ]
    english = [
        ("Move left", "left"),
        ("Move right", "right"),
        ("Jump", "jump"),
        ("Stop", "stop"),
    ]
    headers = {}
    if os.getenv("LOCAL_LLM_REQUIRE_AUTH", "").lower() == "true":
        headers["Authorization"] = f"Bearer {os.environ['LOCAL_LLM_ACCESS_TOKEN']}"
    report = {"base_url": args.base_url, "results": {}}
    with (
        httpx.Client(base_url=args.base_url, headers=headers, timeout=60) as client,
        httpx.Client(
            base_url=args.needle_base_url, headers=headers, timeout=60
        ) as needle_client,
    ):
        health = client.get("/health" if args.direct else "/v1/decisions/status")
        health.raise_for_status()
        assert health.json()["warm"] is True
        report["health"] = health.json()
        if args.direct:
            health = needle_client.get("/health")
            health.raise_for_status()
            assert health.json()["warm"] is True
            report["needle_health"] = health.json()
        for suite, cases in [
            ("laya_ja", japanese),
            ("needle_en", english),
            ("needle_ja", japanese),
        ]:
            rows = []
            for text, expected in cases:
                is_laya = suite == "laya_ja"
                path = "/v1/systemone" if is_laya else "/v1/needle/completions"
                payload = (
                    {"state": text, "questions": questions}
                    if is_laya
                    else {"input": text, "tools": tools}
                )
                started = time.perf_counter()
                selected = needle_client if args.direct and not is_laya else client
                response = selected.post(path, json=payload)
                response.raise_for_status()
                result = response.json()
                if is_laya:
                    action = result["answers"]["action"]
                    actual, confidence = (
                        action["choice"],
                        action.get("answer_confidence"),
                    )
                else:
                    calls = result.get("function_calls", [])
                    actual = None
                    if calls:
                        actual = (
                            calls[0]["arguments"].get("direction")
                            if calls[0]["name"] == "move"
                            else calls[0]["name"]
                        )
                    confidence = result.get("confidence")
                rows.append(
                    {
                        "input": text,
                        "expected": expected,
                        "actual": actual,
                        "correct": actual == expected,
                        "confidence": confidence,
                        "latency_ms": result["latency_ms"],
                        "http_ms": round((time.perf_counter() - started) * 1000, 2),
                        "peak_ram_mb": result.get("peak_ram_mb"),
                    }
                )
            report["results"][suite] = {
                "correct": sum(row["correct"] for row in rows),
                "total": len(rows),
                "median_ms": round(
                    statistics.median(row["latency_ms"] for row in rows), 2
                ),
                "cases": rows,
            }
        # Verify the OpenAI-compatible tool call surface as well as the native endpoint.
        selected = needle_client if args.direct else client
        response = selected.post(
            "/v1/chat/completions",
            json={
                "model": "needle-v3",
                "messages": [{"role": "user", "content": "Move right"}],
                "tools": [{"type": "function", "function": tool} for tool in tools],
                "tool_choice": "required",
            },
        )
        response.raise_for_status()
        call = response.json()["choices"][0]["message"]["tool_calls"][0]["function"]
        assert (
            call["name"] == "move"
            and json.loads(call["arguments"])["direction"] == "right"
        )
        report["chat_tool_call"] = "passed"
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "laya-multilingual",
                "messages": [{"role": "user", "content": "右に移動して"}],
                "questions": questions,
            },
        )
        response.raise_for_status()
        assert (
            json.loads(response.json()["choices"][0]["message"]["content"])["action"][
                "choice"
            ]
            == "right"
        )
        report["chat_decision"] = "passed"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    assert report["results"]["laya_ja"]["correct"] == 4, (
        "Laya Japanese operation check failed"
    )
    assert report["results"]["needle_en"]["correct"] == 4, (
        "Needle English operation check failed"
    )


if __name__ == "__main__":
    main()
