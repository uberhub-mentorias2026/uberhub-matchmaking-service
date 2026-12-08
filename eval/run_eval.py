"""Avaliação reprodutível do matchmaking (CR-02), sobre o mesmo rank_mentors da API.

    python -m eval.run_eval                       # e5 (padrão)
    EMBEDDING_PROVIDER=hashing python -m eval.run_eval
    python -m eval.run_eval -v --out eval/results.json
    python -m eval.run_eval --sweep-floor        # calibra EMBEDDING_COSINE_FLOOR
    python -m eval.run_eval --floor 0.82         # avalia com outro piso, sem mexer no ambiente

Não precisa de banco: cada caso manda a lista de mentores do dataset como
availableMentors, como o Mentorship faz. Métricas:
  - Top-1: o mentor devolvido pela API está entre os esperados (é o que importa no contrato).
  - P@k, R@k, MRR, nDCG@k: qualidade do ranking completo (útil para comparar versões).
  - Proibidos: mentores que não podiam aparecer no top-k.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from app.config import (
    ALGORITHM_VERSION,
    MATCH_CONFIDENCE_HIGH,
    MATCH_CONFIDENCE_MEDIUM,
    SCORE_WEIGHTS,
)
from app.embeddings import get_embedding_provider
from app.embeddings import cosine
from app.matcher import build_query_text, filter_mentors, rank_mentors
from app.embeddings import mentor_passage_text
from app.schemas import MatchmakingRequest
from app.scoring import confidence_for, fold

DATASET_PATH = Path(__file__).parent / "dataset.json"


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


# ---------------------------------------------------------------- execução
def build_request(tc: dict, mentors: list[dict]) -> MatchmakingRequest:
    return MatchmakingRequest.model_validate({**tc["request"], "availableMentors": mentors})


def run_baseline(request: MatchmakingRequest) -> list[str]:
    """Baseline sem modelo: quantas expertises batem exatamente com as áreas; desempate por id."""
    eligible, _ = filter_mentors(request)
    wanted = {fold(e) for e in request.preferences.expertise}
    scored = [(len(wanted & {fold(a) for a in m.areas}), m.mentor_id) for m in eligible]
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [mid for _, mid in scored]


def run_hybrid(request: MatchmakingRequest, provider) -> tuple[list[str], float]:
    outcome = rank_mentors(request, provider=provider)
    return [r.mentor_id for r in outcome.ranked], (outcome.best.total_score if outcome.best else 0.0)


def cosine_stats(cases: list[dict], requests: dict, provider) -> dict:
    """Cosseno consulta × mentor, separado em esperados e demais (base para o piso)."""
    rel, other = [], []
    for tc in cases:
        req = requests[tc["case_id"]]
        query = build_query_text(req)
        if not query:
            continue
        q = provider.embed_query(query)
        eligible, _ = filter_mentors(req)
        for m in eligible:
            c = cosine(q, provider.embed_passage(mentor_passage_text(m.mini_bio or "", m.areas)))
            (rel if m.mentor_id in tc["expected_mentor_ids"] else other).append(c)

    def pct(values: list[float], p: float) -> float:
        values = sorted(values)
        return values[min(len(values) - 1, int(p * (len(values) - 1) + 0.5))] if values else 0.0

    return {
        "expected": {"p10": pct(rel, 0.10), "p50": pct(rel, 0.50), "p90": pct(rel, 0.90)},
        "others": {"p10": pct(other, 0.10), "p50": pct(other, 0.50), "p90": pct(other, 0.90)},
    }


def score_cases(test_cases: list[dict], predictions: dict[str, list[str]]) -> dict:
    per_case, agg = [], {"top1": [], "p": [], "r": [], "rr": [], "ndcg": []}
    violations = order_failures = 0
    for tc in test_cases:
        k = tc.get("k", 3)
        pred = predictions[tc["case_id"]]
        rel = set(tc["expected_mentor_ids"])
        forbidden = sorted(set(pred[:k]) & set(tc.get("forbidden_mentor_ids", [])))
        violations += len(forbidden)
        order_ok = None
        if "expected_order" in tc:
            got = [m for m in pred if m in tc["expected_order"]]
            order_ok = got == tc["expected_order"]
            order_failures += 0 if order_ok else 1
        row = {"case_id": tc["case_id"], "predicted": pred[:k], "forbidden_hits": forbidden, "order_ok": order_ok}
        if rel:
            row.update(
                top1=1.0 if pred and pred[0] in rel else 0.0,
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
        f"Top-1 {mean['top1']:.2f} | P@k {mean['p']:.2f} | R@k {mean['r']:.2f} | "
        f"MRR {mean['rr']:.2f} | nDCG@k {mean['ndcg']:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="grava os resultados em JSON")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--floor", type=float, help="usa este EMBEDDING_COSINE_FLOOR na avaliação")
    parser.add_argument("--sweep-floor", action="store_true", help="varre o piso do cosseno")
    args = parser.parse_args()

    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases, mentors = data["test_cases"], data["mentors"]
    provider = get_embedding_provider()
    if args.floor is not None:
        provider.cosine_floor = args.floor
    requests = {tc["case_id"]: build_request(tc, mentors) for tc in cases}

    baseline = score_cases(cases, {cid: run_baseline(r) for cid, r in requests.items()})
    runs = {cid: run_hybrid(r, provider) for cid, r in requests.items()}
    hybrid = score_cases(cases, {cid: pred for cid, (pred, _) in runs.items()})
    rerun = {cid: run_hybrid(r, provider)[0] for cid, r in requests.items()}
    deterministic = rerun == {cid: pred for cid, (pred, _) in runs.items()}

    print(f"\n=== Avaliação {ALGORITHM_VERSION} | embedding={provider.model_name} ===")
    print(f"{len(mentors)} mentores, {len(cases)} casos | confiança: high >= {MATCH_CONFIDENCE_HIGH}, "
          f"medium >= {MATCH_CONFIDENCE_MEDIUM}\n")
    for b, h in zip(baseline["cases"], hybrid["cases"]):
        top_score = runs[h["case_id"]][1]
        conf = confidence_for(top_score, MATCH_CONFIDENCE_HIGH, MATCH_CONFIDENCE_MEDIUM)
        flags = []
        if h["forbidden_hits"]:
            flags.append(f"PROIBIDO {h['forbidden_hits']}")
        if h["order_ok"] is False:
            flags.append("ORDEM")
        if h.get("top1") == 0.0:
            flags.append("TOP-1 ERRADO")
        print(f"[{h['case_id']}] {h['predicted']} score {top_score:.2f} ({conf}) {' '.join(flags)}")
        if args.verbose:
            print(f"         baseline {b['predicted']}")
            for r in rank_mentors(requests[h["case_id"]], provider=provider).ranked[:3]:
                bd = r.score_breakdown
                print(f"         {r.mentor_id}: score {r.total_score:.2f} | skills {bd.skills_overlap:.2f} "
                      f"| sem {bd.semantic_similarity:.2f} (cos {bd.cosine_raw:.3f}) | lex {bd.lexical_coverage:.2f}")
    print("\n------------------------------------------------------------------")
    print(f"Baseline (áreas exatas): {fmt(baseline['mean'])} | proibidos {baseline['violations']}")
    print(f"Híbrido                : {fmt(hybrid['mean'])} | proibidos {hybrid['violations']}")
    print(f"Determinístico (2 execuções iguais): {'sim' if deterministic else 'NÃO'}")
    print("Médias só sobre casos com expected_mentor_ids não vazio.")
    print("------------------------------------------------------------------")

    stats = cosine_stats(cases, requests, provider)
    print(f"\nCosseno consulta × mentor (piso atual {provider.cosine_floor:.2f}):")
    print("  esperados : p10 {p10:.3f} | p50 {p50:.3f} | p90 {p90:.3f}".format(**stats["expected"]))
    print("  demais    : p10 {p10:.3f} | p50 {p50:.3f} | p90 {p90:.3f}".format(**stats["others"]))
    print("  O piso deve ficar perto do p50 dos demais: abaixo disso, o cosseno não indica relação.")

    sweep = []
    if args.sweep_floor:
        original = provider.cosine_floor
        print("\nVarredura do piso (EMBEDDING_COSINE_FLOOR):")
        for floor in [0.70, 0.75, 0.78, 0.80, 0.82, 0.84, 0.86]:
            provider.cosine_floor = floor
            res = {cid: run_hybrid(r, provider) for cid, r in requests.items()}
            sc = score_cases(cases, {cid: p for cid, (p, _) in res.items()})
            tops = sorted(s for _, s in res.values())
            sweep.append({"floor": floor, **sc["mean"], "violations": sc["violations"], "top_scores": tops})
            print(f"  {floor:.2f} -> {fmt(sc['mean'])} | proibidos {sc['violations']} | "
                  f"scores do 1º: {' '.join(f'{t:.2f}' for t in tops)}")
        provider.cosine_floor = original

    m = hybrid["mean"]
    print("\nLinha para a tabela da ADR-002 (revisão v0.6.0):")
    print(f"  | Híbrido com {provider.model_name.split('/')[-1]} (piso {provider.cosine_floor:.2f}) | "
          + " | ".join(f"{m[k]:.2f}".replace(".", ",") for k in ("top1", "p", "r", "rr", "ndcg"))
          + f" | {hybrid['violations']} |")

    if args.out:
        args.out.write_text(
            json.dumps(
                {
                    "algorithm_version": ALGORITHM_VERSION,
                    "embedding_model": provider.model_name,
                    "weights": SCORE_WEIGHTS.model_dump(),
                    "baseline": baseline,
                    "hybrid": hybrid,
                    "top_scores": {cid: s for cid, (_, s) in runs.items()},
                    "deterministic": deterministic,
                    "cosine_floor": provider.cosine_floor,
                    "cosine_stats": stats,
                    "floor_sweep": sweep,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nResultados gravados em {args.out}")


if __name__ == "__main__":
    main()
