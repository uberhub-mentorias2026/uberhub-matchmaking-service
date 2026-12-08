"""Avaliação reprodutível do matchmaking (CR-02 / CR-07).

Um comando faz tudo: carrega os mentores pelo indexer real, roda o baseline SQL e o
pipeline híbrido (o mesmo rank_candidates da API) e imprime as métricas.

    python -m eval.run_eval --reset                 # e5 (padrão)
    EMBEDDING_PROVIDER=hashing python -m eval.run_eval --reset
    python -m eval.run_eval --reset --sweep-threshold   # calibra o limiar (CR-07)
    python -m eval.run_eval --reset --out eval/results.json

--reset APAGA mentors_index e processed_events do banco em EVAL_DATABASE_URL
(ou DATABASE_URL). Use um banco de desenvolvimento.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from app.config import ALGORITHM_VERSION, DATABASE_URL, OPERATIONAL_FIT_THRESHOLD, SCORE_WEIGHTS
from app.embeddings import get_embedding_provider
from app.indexer import upsert_mentor_event
from app.matcher import rank_candidates
from app.origin_client import OriginMentorStatus, StaticOriginClient
from app.reindex import reindex
from app.schemas import MatchRequestCreate, MentorProfileEvent

DATASET_PATH = Path(__file__).parent / "dataset.json"

BASELINE_SQL = """
    SELECT mentor_id
    FROM mentors_index
    WHERE is_active = TRUE
      AND language = %(language)s
      AND (format = %(format)s OR format = 'hibrido')
      AND experience_years >= %(min_experience_years)s
    ORDER BY
      COALESCE(cardinality(ARRAY(
          SELECT unnest(skills) INTERSECT SELECT unnest(%(tags)s::text[])
      )), 0) DESC,
      experience_years DESC,
      current_load ASC,
      mentor_id ASC
    LIMIT %(limit)s;
"""


# ---------------------------------------------------------------- métricas
def precision_at_k(pred: list[str], rel: set[str], k: int) -> float:
    return len(set(pred[:k]) & rel) / k


def recall_at_k(pred: list[str], rel: set[str], k: int) -> float:
    return len(set(pred[:k]) & rel) / len(rel) if rel else 0.0


def reciprocal_rank(pred: list[str], rel: set[str]) -> float:
    for i, mid in enumerate(pred, start=1):
        if mid in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(pred: list[str], rel: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, mid in enumerate(pred[:k], start=1) if mid in rel)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / ideal if ideal else 0.0


# ---------------------------------------------------------------- carga
def load_mentors(conn_url: str, mentors: list[dict], reset: bool) -> None:
    if reset:
        with psycopg.connect(conn_url) as conn:
            conn.execute("TRUNCATE mentors_index, processed_events;")
            conn.commit()
    provider = get_embedding_provider()
    for m in mentors:
        event = MentorProfileEvent(event_id=f"eval-{m['mentor_id']}-v1", version=1, **m)
        upsert_mentor_event(event, provider=provider, database_url=conn_url)
    # Sem --reset, garante que vetores de outro modelo sejam recalculados.
    reindex(conn_url)


def build_origin(data: dict) -> StaticOriginClient:
    state = {
        m["mentor_id"]: OriginMentorStatus(
            mentor_id=m["mentor_id"],
            is_active=m["is_active"],
            available_slots=max(0, m["max_load"] - m["current_load"]),
        )
        for m in data["mentors"]
    }
    for mid, ov in data.get("origin_overrides", {}).items():
        state[mid] = OriginMentorStatus(
            mentor_id=mid, is_active=ov["is_active"], available_slots=ov["available_slots"]
        )
    return StaticOriginClient(state)


# ---------------------------------------------------------------- execução
def run_baseline(conn: psycopg.Connection, tc: dict) -> list[str]:
    req = tc["request"]
    with conn.cursor() as cur:
        cur.execute(
            BASELINE_SQL,
            {
                "tags": req["tags"],
                "language": req["filters"]["language"],
                "format": req["filters"]["format"],
                "min_experience_years": req["filters"]["min_experience_years"],
                "limit": req["limit"],
            },
        )
        return [r[0] for r in cur.fetchall()]


def run_hybrid(conn, tc, origin, threshold=None) -> list[str]:
    payload = MatchRequestCreate(**tc["request"])
    outcome = rank_candidates(conn, payload, origin, fit_threshold=threshold)
    return [c.mentor_id for c in outcome.selected]


def score_cases(test_cases: list[dict], predictions: dict[str, list[str]]) -> dict:
    per_case, agg = [], {"p": [], "r": [], "rr": [], "ndcg": []}
    violations = 0
    order_failures = 0
    for tc in test_cases:
        k = tc["request"]["limit"]
        pred = predictions[tc["case_id"]]
        rel = set(tc["expected_mentor_ids"])
        forbidden = sorted(set(pred) & set(tc.get("forbidden_mentor_ids", [])))
        violations += len(forbidden)
        order_ok = None
        if "expected_order" in tc:
            exp = tc["expected_order"]
            got = [m for m in pred if m in exp]
            order_ok = got == exp
            order_failures += 0 if order_ok else 1
        row = {"case_id": tc["case_id"], "predicted": pred, "forbidden_hits": forbidden, "order_ok": order_ok}
        if rel:
            row.update(
                p=precision_at_k(pred, rel, k),
                r=recall_at_k(pred, rel, k),
                rr=reciprocal_rank(pred, rel),
                ndcg=ndcg_at_k(pred, rel, k),
            )
            for key in agg:
                agg[key].append(row[key])
        per_case.append(row)
    mean = {key: (sum(v) / len(v) if v else 0.0) for key, v in agg.items()}
    return {"cases": per_case, "mean": mean, "violations": violations, "order_failures": order_failures}


def fmt(mean: dict) -> str:
    return (
        f"P@k {mean['p']:.2f} | R@k {mean['r']:.2f} | MRR {mean['rr']:.2f} | nDCG@k {mean['ndcg']:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reset", action="store_true", help="limpa o índice antes de carregar")
    parser.add_argument("--sweep-threshold", action="store_true", help="varre OPERATIONAL_FIT_THRESHOLD")
    parser.add_argument("--out", type=Path, help="grava os resultados em JSON")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    conn_url = os.getenv("EVAL_DATABASE_URL", DATABASE_URL)
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases = data["test_cases"]
    provider = get_embedding_provider()
    origin = build_origin(data)

    load_mentors(conn_url, data["mentors"], args.reset)

    with psycopg.connect(conn_url) as conn:
        register_vector(conn)
        baseline = score_cases(cases, {tc["case_id"]: run_baseline(conn, tc) for tc in cases})
        hybrid_preds = {tc["case_id"]: run_hybrid(conn, tc, origin) for tc in cases}
        hybrid = score_cases(cases, hybrid_preds)
        rerun = {tc["case_id"]: run_hybrid(conn, tc, origin) for tc in cases}
        deterministic = rerun == hybrid_preds

        sweep = []
        if args.sweep_threshold:
            for t in [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
                res = score_cases(cases, {tc["case_id"]: run_hybrid(conn, tc, origin, t) for tc in cases})
                sweep.append({"threshold": t, **res["mean"], "violations": res["violations"]})

    print(f"\n=== Avaliação {ALGORITHM_VERSION} | embedding={provider.model_name} ===")
    print(f"{len(data['mentors'])} mentores, {len(cases)} casos | limiar atual {OPERATIONAL_FIT_THRESHOLD}\n")
    for b, h in zip(baseline["cases"], hybrid["cases"]):
        flags = []
        if h["forbidden_hits"]:
            flags.append(f"PROIBIDO {h['forbidden_hits']}")
        if h["order_ok"] is False:
            flags.append("ORDEM")
        extra = f"  nDCG {h['ndcg']:.2f}" if "ndcg" in h else ""
        print(f"[{h['case_id']}] híbrido {h['predicted']}{extra} {' '.join(flags)}")
        if args.verbose:
            print(f"         baseline {b['predicted']}")
    print("\n------------------------------------------------------------------")
    print(f"Baseline SQL : {fmt(baseline['mean'])} | proibidos {baseline['violations']}")
    print(f"Híbrido      : {fmt(hybrid['mean'])} | proibidos {hybrid['violations']}")
    print(f"Delta P@k    : {hybrid['mean']['p'] - baseline['mean']['p']:+.2f}")
    print(f"Determinístico (2 execuções iguais): {'sim' if deterministic else 'NÃO'}")
    print("Métricas médias só sobre casos com expected_mentor_ids não vazio.")
    print("------------------------------------------------------------------")
    if sweep:
        print("\nVarredura do limiar de atenuação (CR-07):")
        for s in sweep:
            print(f"  {s['threshold']:.2f} -> {fmt(s)} | proibidos {s['violations']}")

    if args.out:
        args.out.write_text(
            json.dumps(
                {
                    "algorithm_version": ALGORITHM_VERSION,
                    "embedding_model": provider.model_name,
                    "weights": SCORE_WEIGHTS.model_dump(),
                    "threshold": OPERATIONAL_FIT_THRESHOLD,
                    "baseline": baseline,
                    "hybrid": hybrid,
                    "deterministic": deterministic,
                    "sweep": sweep,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nResultados gravados em {args.out}")


if __name__ == "__main__":
    main()
