# Architecture Decision Records (ADRs) — UberHub Matchmaking Service

Registro das decisões arquiteturais estruturais tomadas durante a concepção e evolução do serviço de matchmaking (`v0.1.0` a `v0.5.0`), detalhando o contexto técnico, as opções avaliadas, a decisão adotada e suas consequências operacionais.

---

## ADR-001: Processamento Assíncrono com `202 Accepted` e `Idempotency-Key`

* **Status:** Aceito
* **Data:** 2026-11
* **Contexto:** O fluxo de recomendação envolve geração de embeddings, busca híbrida no banco de dados, chamada de rede em lote ao Sistema de Origem para revalidação de vagas e gravação de trilha de auditoria. Executar todas essas etapas de forma síncrona na requisição HTTP acopla a latência do cliente ao tempo de resposta da rede externa e expõe o sistema a falhas em cascata ou duplicação de pedidos em caso de *retry* do cliente.
* **Decisão:** Expor `POST /match-requests` de forma assíncrona, persistindo o pedido com status inicial `processing`, retornando imediatamente `HTTP 202 Accepted` com um `match_request_id` (UUID) e delegando a execução para um worker em background. Exigir/suportar o cabeçalho `Idempotency-Key` para garantir que reenvios do cliente retornem o mesmo identificador sem reprocessar o pipeline.
* **Consequências:**
  * *Positivas:* Baixa latência de resposta na ingestão, isolamento contra lentidão do Sistema de Origem e proteção nativa contra cliques duplos ou retentativas de rede.
  * *Negativas / Trade-offs:* O cliente precisa realizar *polling* em `GET /match-requests/{id}` (ou aguardar webhook futuro) para obter o ranking final.

---

## ADR-002: Busca Híbrida (Vetorial + Full-Text Search) com Reciprocal Rank Fusion (RRF)

* **Status:** Aceito
* **Data:** 2026-11
* **Contexto:** Consultas baseadas exclusivamente em filtros SQL exatos falham quando o mentorado descreve sua necessidade sem usar as mesmas tags cadastradas pelo mentor (*gap lexical*, evidenciado no caso de teste `tc_02`). Por outro lado, buscas puramente vetoriais podem diluir correspondências exatas de termos técnicos específicos e exigem calibração complexa de limiares de distância.
* **Decisão:** Utilizar o próprio PostgreSQL como motor unificado de recuperação híbrida, combinando similaridade de cosseno via extensão `pgvector` (`<=>`) e busca lexical ponderada em português via `tsvector` + índice `GIN` (`ts_rank_cd`). Fundir os dois rankings utilizando **Reciprocal Rank Fusion (RRF)**:
  $$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{vetorial}}(d)} + \frac{1}{k + \text{rank}_{\text{lexical}}(d)} \quad (k = 60)$$
  Aplicar o pré-filtro rígido (idioma, formato, experiência mínima) antes da fusão e recuperar uma margem de segurança de $K = 4 \times N$ candidatos.
* **Implementação do vetor (revisão v0.5.0, CR-01):** até a v0.4.0 o "embedding" era um hashing de n-gramas de caracteres, sem modelo. Ele não captura sinônimos ("backend Java" × "especialista em JVM e Spring" dava 0,00) e aproxima termos que só compartilham letras ("Java" × "JavaScript" dava 0,33). A partir da v0.5.0 o vetor vem de `intfloat/multilingual-e5-small` (384 dimensões, prefixos `query:`/`passage:`) atrás da interface `EmbeddingProvider`; o hashing ficou apenas como dublê de teste. Cada linha de `mentors_index` grava `embedding_model` e `text_hash`, e o vetor só é recalculado quando o texto muda.
* **Evidência (revisão v0.5.0, CR-02):** o "MRR 1,00" anterior não é reproduzível: os scripts não rodavam (import inexistente, desempacotamento errado), a carga gravava vetores aleatórios sem `search_tsv` e o baseline 0,53 estava fixo no código. A avaliação agora roda com um comando (`python -m eval.run_eval --reset`), carrega os mentores pelo indexador real, calcula o baseline no próprio script e reporta P@k, R@k, MRR e nDCG@k em 14 mentores e 10 casos, incluindo Java × JavaScript, sinônimo sem palavra em comum, mentor suspenso na origem, vaga zerada e empate.

  | Configuração | P@k | R@k | MRR | nDCG@k | Proibidos no top-k |
  | --- | --- | --- | --- | --- | --- |
  | Baseline SQL (tags + experiência) | 0,52 | 0,94 | 0,87 | 0,85 | 2 |
  | Híbrido com dublê de hashing | 0,48 | 0,83 | 0,89 | 0,84 | 0 |
  | Híbrido com e5-small | _preencher_ | _preencher_ | _preencher_ | _preencher_ | _preencher_ |

  Com o dublê, o híbrido não supera o baseline em precisão e erra o caso de sinônimo (tc_07), o que confirma que o ganho prometido depende do modelo real. A linha do e5 deve ser preenchida com a saída de `python -m eval.run_eval --reset --out eval/results.json`.
* **Consequências:**
  * *Positivas:* Elimina a necessidade de manter duas infraestruturas separadas (ex: banco relacional + Elasticsearch) e dispensa normalização entre escalas de cosseno e BM25/TSRank. O conjunto de avaliação ainda é pequeno; os números servem para comparar versões, não como estimativa de qualidade em produção.
  * *Negativas / Trade-offs:* Aumenta o custo de escrita na tabela `mentors_index`, pois cada atualização de texto precisa recalcular o vetor e o `search_tsv`. O modelo adiciona à imagem o torch CPU (algumas centenas de MB) e cerca de 470 MB de pesos (118 M parâmetros).

---

## ADR-003: Consistência Eventual em Duas Camadas (Indexação Versionada + Revalidação Batch)

* **Status:** Aceito
* **Data:** 2026-11
* **Contexto:** O serviço de matchmaking mantém uma projeção local (`mentors_index`) alimentada por eventos assíncronos vindos do Sistema de Origem. Em arquiteturas orientadas a eventos, mensagens podem chegar duplicadas, fora de ordem ou com atraso suficiente para que um mentor fique sem vagas antes que o índice local seja atualizado.
* **Decisão:** Mitigar a inconsistência eventual em duas frentes complementares:
  1. **Na Escrita (Ingestão de Eventos):** Registrar `event_id` na tabela `processed_events` para idempotência estrita e aplicar *upsert* monotônico (`ON CONFLICT (mentor_id) DO UPDATE ... WHERE EXCLUDED.version > mentors_index.version`), descartando eventos atrasados (`stale_version_ignored`).
  2. **Na Leitura (Execução do Match):** Consultar o Sistema de Origem em lote (`revalidate_batch`) para os $4 \times N$ candidatos recuperados antes de definir o `Top-N` final, descartando mentores inativos ou com `available_slots <= 0` na fonte da verdade.
* **Consequências:**
  * *Positivas:* Impede corrupção do índice por eventos reordenados na fila e garante que o mentorado não receba recomendações de mentores indisponíveis no momento do match.
  * *Negativas / Trade-offs:* Adiciona uma chamada de rede em lote no caminho crítico do worker de matching.

---

## ADR-004: Resiliência na Revalidação com Circuit Breaker e Degradação Controlada

* **Status:** Aceito
* **Data:** 2026-11
* **Contexto:** Tornar a revalidação síncrona no Sistema de Origem um requisito bloqueante faria com que qualquer indisponibilidade ou pico de latência na origem derrubasse integralmente o serviço de matchmaking.
* **Status (revisão v0.5.0):** Em revisão. A implementação atual não cumpre o que esta ADR descreve, e a análise integrada com o Mentorship torna a revalidação na origem uma evolução futura (a lista de mentores aprovados chega no próprio pedido). Será revista na etapa de mudança de endpoint.
* **Divergência conhecida (CR-03 / CR-17):** o `ResilientOriginClient` consulta um dicionário fixo, sem HTTP; o timeout é medido depois da chamada; e o breaker conta tentativas, não pedidos, então um único pedido com 2 retries já abre o circuito, ao contrário das "3 falhas consecutivas" descritas abaixo. A regra correta é contar 1 falha por pedido que esgotou as tentativas.
* **Decisão:** Encapsular a comunicação no `ResilientOriginClient` com timeout estrito, retentativas com *backoff* e padrão **Circuit Breaker** (abertura automática após 3 pedidos consecutivos com falha, por 15 segundos). Quando o circuito estiver aberto ou as tentativas falharem, acionar fallback automático para a capacidade local estimada (`max_load - current_load` em `mentors_index`), concluindo o pedido com `"status": "completed"` e sinalizando explicitamente `"revalidation_status": "unrevalidated"`.
* **Consequências:**
  * *Positivas:* Alta disponibilidade do serviço mesmo sob falha total do Sistema de Origem, mantendo transparência para o consumidor da API sobre o nível de garantia da disponibilidade retornada.
  * *Negativas / Trade-offs:* Durante janelas de degradação (`unrevalidated`), existe risco residual de recomendar um mentor cuja vaga foi ocupada segundos antes da falha da origem.

---

## ADR-005: Scoring Multi-Critério Configurável, Atenuação Operacional e Trilha Auditável

* **Status:** Aceito
* **Data:** 2026-11
* **Contexto:** Algoritmos de recomendação opacos dificultam a depuração de resultados ruins e geram desconfiança operacional. Além disso, durante os experimentos da `v0.2.0`, observou-se que critérios logísticos (agenda livre e horários) podiam somar pontos suficientes para promover candidatos sem aderência técnica ao `Top-3`.
* **Decisão:** Decompor o score final em 5 dimensões normalizadas `[0.0, 1.0]` (`skills_overlap`, `semantic_similarity`, `seniority_fit`, `mentor_load`, `availability_fit`) governadas por pesos configuráveis (`ScoreWeights`, fonte única, sobrescrita por `MATCH_WEIGHT_*`). Introduzir um fator de atenuação (`OPERATIONAL_ATTENUATION`, padrão `0.35x`) sobre os critérios operacionais sempre que a aderência técnica for inferior a `OPERATIONAL_FIT_THRESHOLD` (padrão `0.25`). Desde a v0.5.0 a aderência técnica usa só sinais absolutos (sobreposição de skills e cosseno reescalado pelo piso do modelo), não a posição no RRF, e o limiar é calibrado com `python -m eval.run_eval --sweep-threshold`. O antigo `goal_alignment` foi renomeado para `availability_fit`, porque mede horário e formato, não objetivos. Cada decisão grava os pesos usados, e os candidatos descartados na revalidação vão para `match_discards` com o motivo (`inactive`, `no_slots`, `missing_in_origin`). Persistir cada recomendação, seu `score_breakdown` e a `algorithm_version` na tabela `match_decisions`, complementada pelo endpoint `POST /match-requests/{id}/feedback`.
* **Consequências:**
  * *Positivas:* Toda recomendação é reproduzível, explicável via API (`GET /decisions/{mentor_id}` e campo `explanation`), protegida contra distorções logísticas e preparada para calibração futura orientada a dados reais de aceite/rejeição.
  * *Negativas / Trade-offs:* Crescimento contínuo das tabelas `match_decisions` e `match_feedback`, exigindo política de retenção ou particionamento em escala de produção.