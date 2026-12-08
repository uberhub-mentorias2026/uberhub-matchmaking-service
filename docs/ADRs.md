# Architecture Decision Records (ADRs) — UberHub Matchmaking Service

Registro das decisões arquiteturais estruturais tomadas durante a concepção e evolução do serviço de matchmaking (`v0.1.0` a `v0.6.0`), detalhando o contexto técnico, as opções avaliadas, a decisão adotada e suas consequências operacionais.

---

## ADR-001: Processamento Assíncrono com `202 Accepted` e `Idempotency-Key`

* **Status:** Substituída pela ADR-006 (v0.6.0). `POST /match-requests` foi removido.
* **Data:** 2026-11
* **Contexto:** O fluxo de recomendação envolve geração de embeddings, busca híbrida no banco de dados, chamada de rede em lote ao Sistema de Origem para revalidação de vagas e gravação de trilha de auditoria. Executar todas essas etapas de forma síncrona na requisição HTTP acopla a latência do cliente ao tempo de resposta da rede externa e expõe o sistema a falhas em cascata ou duplicação de pedidos em caso de *retry* do cliente.
* **Decisão:** Expor `POST /match-requests` de forma assíncrona, persistindo o pedido com status inicial `processing`, retornando imediatamente `HTTP 202 Accepted` com um `match_request_id` (UUID) e delegando a execução para um worker em background. Exigir/suportar o cabeçalho `Idempotency-Key` para garantir que reenvios do cliente retornem o mesmo identificador sem reprocessar o pipeline.
* **Consequências:**
  * *Positivas:* Baixa latência de resposta na ingestão, isolamento contra lentidão do Sistema de Origem e proteção nativa contra cliques duplos ou retentativas de rede.
  * *Negativas / Trade-offs:* O cliente precisa realizar *polling* em `GET /match-requests/{id}` (ou aguardar webhook futuro) para obter o ranking final.

---

## ADR-002: Busca Híbrida (Vetorial + Full-Text Search) com Reciprocal Rank Fusion (RRF)

* **Status:** Aceito, revisada na v0.6.0 (ver "Revisão v0.6.0" no fim desta ADR)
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
* **Revisão v0.6.0 (ADR-006):** os candidatos agora chegam no pedido (`availableMentors`, dezenas de mentores), então não há etapa de recuperação no banco. O híbrido passou a ser feito em memória sobre a lista recebida: cosseno do e5 entre a consulta (`expertise` + `description`, se vier) e o texto do mentor (`miniBio` + `areas`), mais cobertura lexical (palavras da consulta nas áreas ou na bio, sem acento e com plural simples). Os dois entram no score como sinais absolutos (ADR-005). O RRF dos rankings vetorial e lexical ficou como critério de desempate, e `mentorId` fecha o desempate. O vetor de cada mentor fica em cache por hash do texto e modelo (`mentor_embeddings` e memória do processo), então só é calculado quando o texto muda. A avaliação roda sem banco (`python -m eval.run_eval`), com o mesmo `rank_mentors` da API:

  | Configuração (v0.6.0) | Top-1 | P@k | R@k | MRR | nDCG@k | Proibidos no top-k |
  | --- | --- | --- | --- | --- | --- | --- |
  | Baseline (expertise = área, exata) | 0,89 | 0,41 | 0,72 | 0,90 | 0,76 | 0 |
  | Híbrido com dublê de hashing | 0,89 | 0,44 | 0,78 | 0,90 | 0,80 | 0 |
  | Híbrido com e5-small (piso 0,70, rodado em 08/12) | 0,89 | 0,48 | 0,89 | 0,94 | 0,87 | 0 |

  Com o dublê e com o e5, o único Top-1 errado foi o caso de sinônimo (tc_07): o e5 pôs m_010 (JVM e garbage collector) em 2º, atrás de m_003. A expertise do caso incluía "Desempenho em produção", e "produção" aparece literalmente na bio de m_003, então o caso media uma coincidência lexical, não o sinônimo; a partir da v0.6.0 ele usa só "Coleta de lixo" e "Máquina virtual". Medido com o e5-small, o cosseno fica quase todo entre 0,80 e 0,95 (um par sem relação deu 0,85), por isso o piso `EMBEDDING_COSINE_FLOOR` é calibrado com `python -m eval.run_eval --sweep-floor`, que também imprime a linha desta tabela. Os scores do 1º colocado separaram bem os casos: acertos entre 0,76 e 0,86 e casos sem mentor adequado entre 0,24 e 0,28, o que mantém os limiares de confiança em 0,60 e 0,35.

---

## ADR-003: Consistência Eventual em Duas Camadas (Indexação Versionada + Revalidação Batch)

* **Status:** Substituída pela ADR-006 (v0.6.0). O índice por eventos (`mentors_index`, `processed_events`, `/events/mentors`) e a revalidação foram removidos: a lista de aprovados chega do Profile em cada pedido e já é a fonte da verdade.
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

* **Status:** Substituída pela ADR-006 (v0.6.0). Sem revalidação na origem não há chamada externa a proteger; o `ResilientOriginClient` e o circuit breaker foram removidos (CR-03). Se o índice por eventos voltar como evolução, esta ADR volta com a regra corrigida abaixo.
* **Data:** 2026-11
* **Contexto:** Tornar a revalidação síncrona no Sistema de Origem um requisito bloqueante faria com que qualquer indisponibilidade ou pico de latência na origem derrubasse integralmente o serviço de matchmaking.
* **Histórico (revisão v0.5.0):** Em revisão. A implementação atual não cumpre o que esta ADR descreve, e a análise integrada com o Mentorship torna a revalidação na origem uma evolução futura (a lista de mentores aprovados chega no próprio pedido). Será revista na etapa de mudança de endpoint.
* **Divergência conhecida (CR-03 / CR-17):** o `ResilientOriginClient` consulta um dicionário fixo, sem HTTP; o timeout é medido depois da chamada; e o breaker conta tentativas, não pedidos, então um único pedido com 2 retries já abre o circuito, ao contrário das "3 falhas consecutivas" descritas abaixo. A regra correta é contar 1 falha por pedido que esgotou as tentativas.
* **Decisão:** Encapsular a comunicação no `ResilientOriginClient` com timeout estrito, retentativas com *backoff* e padrão **Circuit Breaker** (abertura automática após 3 pedidos consecutivos com falha, por 15 segundos). Quando o circuito estiver aberto ou as tentativas falharem, acionar fallback automático para a capacidade local estimada (`max_load - current_load` em `mentors_index`), concluindo o pedido com `"status": "completed"` e sinalizando explicitamente `"revalidation_status": "unrevalidated"`.
* **Consequências:**
  * *Positivas:* Alta disponibilidade do serviço mesmo sob falha total do Sistema de Origem, mantendo transparência para o consumidor da API sobre o nível de garantia da disponibilidade retornada.
  * *Negativas / Trade-offs:* Durante janelas de degradação (`unrevalidated`), existe risco residual de recomendar um mentor cuja vaga foi ocupada segundos antes da falha da origem.

---

## ADR-005: Scoring Multi-Critério Configurável e Trilha Auditável

* **Status:** Aceito, revisada na v0.6.0
* **Data:** 2026-11 (revisão 2026-12)
* **Contexto:** Algoritmos de recomendação opacos dificultam a depuração de resultados ruins. Até a v0.5.0 o score tinha 5 dimensões, mas o Profile só fornece `mentorId`, `miniBio`, `areas`, `schedulingLink` e `status`: idioma, formato, experiência, carga e agenda não existem em nenhum serviço.
* **Decisão (v0.6.0):** O score usa só sinais que existem, todos em escala absoluta `[0, 1]`:
  * `skills_overlap`: fração dos itens de `expertise` atendidos por alguma área ("Spring" casa com "Spring Boot"; "Java" não casa com "JavaScript");
  * `semantic_similarity`: cosseno do e5 reescalado pelo piso do modelo (`EMBEDDING_COSINE_FLOOR`);
  * `lexical_coverage`: fração das palavras da consulta presentes nas áreas (1,0) ou só na bio (0,6).

  `matchScore` é a média ponderada dos sinais que se aplicam (sem `expertise`, o `skills_overlap` sai da conta junto com o peso). Pesos padrão 0,35 / 0,45 / 0,20 em `ScoreWeights`, fonte única, sobrescritos por `MATCH_WEIGHT_*`. `confidence` vem do próprio `matchScore`: `high` a partir de `MATCH_CONFIDENCE_HIGH` (0,60), `medium` a partir de `MATCH_CONFIDENCE_MEDIUM` (0,35), senão `low`. Como o score é absoluto, a atenuação operacional (CR-07) deixou de ser necessária e foi removida. Cada chamada grava `match_requests` (status `completed`, `no_match` ou `failed`, com motivo e duração), os primeiros colocados em `match_decisions` (com pesos e breakdown) e os descartados em `match_discards` (`not_approved`, `self_match`, `duplicate`, `excluded`, `invalid`). A auditoria é lida em `GET /api/v1/matchmaking/requests/{id}` e `GET /api/v1/matchmaking/decisions/{mentorId}`, só com `ROLE_ADMIN` ou `ROLE_SERVICE`.
* **Consequências:**
  * *Positivas:* O score de um mentor não depende de quem mais está na lista, então `confidence` tem o mesmo significado em todo pedido. Toda decisão é reproduzível pela auditoria.
  * *Negativas / Trade-offs:* Os limiares de confiança precisam ser calibrados com o e5 (`python -m eval.run_eval` mostra o score do 1º colocado de cada caso). A auditoria cresce a cada pedido e precisa de política de retenção em produção.

---

## ADR-006: Endpoint Síncrono Compatível com o Mentorship (`POST /api/v1/matchmaking`)

* **Status:** Aceito
* **Data:** 2026-12
* **Contexto:** O Mentorship já chama `POST /api/v1/matchmaking` (`HttpMatchmakingClient`), de forma síncrona, repassando o JWT do mentorado e a lista de mentores aprovados do Profile, e espera `{mentorId, matchScore, confidence}`. Qualquer erro, ou `mentorId` vazio, deixa a mentoria em `pending_match`. O contrato segue o README do professor, que o projeto trata como fonte da verdade. A análise integrada recomendou adaptar o matchmaking em vez de pedir mudança ao Mentorship.
* **Decisão:**
  * Expor `POST /api/v1/matchmaking` síncrono, com o corpo do Mentorship em camelCase, tolerando campos extras e listas nulas. Campos opcionais acrescentados para o futuro: `preferences.description`, `mentorshipId` e `excludedMentorIds` (troca de mentor).
  * Responder 200 com `{mentorId, matchScore, confidence}`. Sem mentor elegível, 404 `no_eligible_mentor`; falha do modelo, 503 `matchmaking_unavailable`. Erros no formato do Mentorship `{status, error, message, path, timestamp}`; validação é 400 `validation_error`, como no Spring.
  * Autenticar com JWT HS256 e o `JWT_SECRET` compartilhado. Qualquer token válido chama o match (o Mentorship repassa o token do mentorado); a auditoria exige `ROLE_ADMIN` ou `ROLE_SERVICE`. Roles lidas como no `JwtRolesConverter` do Mentorship.
  * Remover o fluxo assíncrono, o índice por eventos, a fila em memória e a revalidação mock (CR-03, CR-08, CR-09, CR-10 fechados por remoção). O banco guarda só cache de vetores e auditoria: se cair, o match responde sem eles e o `/health` mostra `degraded`.
  * Carregar o modelo na subida (`EMBEDDING_WARMUP`), porque o `RestClient` do Mentorship não tem timeout.
  * Devolver `X-Match-Request-Id` (e `X-Correlation-Id`, se veio) no cabeçalho, sem mudar o corpo (CR-12). OpenAPI versionado em `docs/openapi.json`.
* **Consequências:**
  * *Positivas:* O Mentorship integra sem mudar código: basta `MATCHMAKING_URL=http://<host>:8083` e `MATCHMAKING_STUB=false`. Menos peças para manter antes da entrega.
  * *Negativas / Trade-offs:* Cada pedido calcula o vetor da consulta e de mentores novos (latência na casa de dezenas de ms com o e5 em CPU e cache quente). Sem `expertise` nem `description`, não há o que comparar: o serviço devolve o primeiro mentor por `mentorId` com `matchScore` 0 e `confidence` `low`. O ideal é o Mentorship exigir `expertise`.
