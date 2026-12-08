# One-Pager: Matchmaking de Mentores (v0.6.0)

## 1. Contexto e objetivo

Quando um mentorado pede mentoria, o **Mentorship** busca os mentores aprovados no **Profile** e pergunta ao matchmaking qual deles é o mais compatível. O matchmaking só recomenda: quem cria a mentoria e grava o mentor é o Mentorship.

## 2. Responsabilidades do serviço

- Receber `POST /api/v1/matchmaking` com `menteeId`, `preferences` e `availableMentors`, e responder `{mentorId, matchScore, confidence}` na hora.
- Ranquear os mentores recebidos com embeddings `multilingual-e5-small` (miniBio + areas) e sinais lexicais.
- Validar o JWT HS256 repassado pelo Mentorship.
- Registrar cada decisão: ranking, pesos, descartados e motivo.
- Fora do escopo: índice próprio de mentores, capacidade e agenda (o agendamento é externo, via `schedulingLink`), extração por LLM.

## 3. Pipeline

1. **Filtro:** descarta mentor sem id, duplicado, o próprio mentorado, os de `excludedMentorIds` e quem tem status diferente de `APPROVED`. Cada descarte é gravado com o motivo.
2. **Consulta:** `expertise` (e `description`, se um dia vier).
3. **Sinais por mentor:** `skills_overlap` (expertise × areas), `semantic_similarity` (cosseno do e5 reescalado) e `lexical_coverage` (palavras da consulta nas áreas ou na bio).
4. **Score e desempate:** média ponderada dos sinais; RRF dos rankings vetorial e lexical desempata; depois `mentorId`.
5. **Resposta:** o 1º colocado, com `confidence` derivada do score.

O vetor de cada mentor fica em cache por hash do texto. Se o banco cair, o match continua (sem cache em banco e sem auditoria).

## 4. Algoritmo de scoring

```
matchScore = ( 0,35 * skills_overlap      # itens de expertise atendidos por alguma área
             + 0,45 * semantic_similarity # (cosseno - 0,70) / 0,30, limitado a [0, 1]
             + 0,20 * lexical_coverage    # palavra na área = 1; só na bio = 0,6
             ) / soma dos pesos dos sinais que se aplicam

confidence = high (>= 0,60) | medium (>= 0,35) | low
```

Pesos em `ScoreWeights` (sobrescreva com `MATCH_WEIGHT_<CAMPO>`); limiares em `MATCH_CONFIDENCE_HIGH` e `MATCH_CONFIDENCE_MEDIUM`.

## 5. Endpoints (v0.6.0)

| Método | Endpoint | Acesso | Descrição |
| --- | --- | --- | --- |
| GET | `/health` | aberto | Saúde do serviço e do banco |
| POST | `/api/v1/matchmaking` | qualquer JWT válido | Melhor mentor entre os `availableMentors` |
| GET | `/api/v1/matchmaking/requests/{id}` | `ROLE_ADMIN`, `ROLE_SERVICE` | Pedido, ranking e descartados |
| GET | `/api/v1/matchmaking/decisions/{mentorId}` | `ROLE_ADMIN`, `ROLE_SERVICE` | Histórico de decisões do mentor |

Respostas de erro: `{status, error, message, path, timestamp}`. Sem mentor elegível: 404 `no_eligible_mentor` (o Mentorship mantém `pending_match`).
