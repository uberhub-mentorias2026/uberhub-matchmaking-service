# One-Pager: Sistema de Matchmaking e Alocação de Mentores

## 1. Contexto e Objetivo

O sistema realiza a recomendação e alocação de mentores baseando-se em um pipeline de busca, ranqueamento e revalidação. O fluxo é acionado pelo **Admin**, que cria a necessidade, recebe o resultado ranqueado e decide a alocação final da vaga.

## 2. Responsabilidades do Serviço

- Indexar mentores (bio + skills) com embeddings `multilingual-e5-small` e busca lexical em português.
    
- Recuperar candidatos por busca híbrida (vetorial + full-text, fundidos por RRF).
    
- Calcular o score multi-critério e registrar a decisão (pesos usados, breakdown e descartados).
    
- Fora do escopo atual: extração de tags por LLM e alocação da vaga (quem aloca é o Mentorship).
    

## 3. Arquitetura e Pipeline de Decisão

O pipeline completo ocorre de forma isolada dentro do serviço de matching, processando os candidatos nas seguintes etapas:

1. **Pré-filtro:** Filtra o índice próprio (que contém skills, bio e embeddings) por idioma (ex: pt-BR) e status de mentor ativo.
    
2. **Busca Híbrida:** Utiliza busca vetorial combinada com palavra-chave. A busca é feita com uma margem de segurança maior (3 a 5 vezes o tamanho do pedido) para separar da revalidação.
    
3. **Revalidação:** Executa uma consulta em lote à fonte da verdade no Sistema de Origem para garantir que os dados dos candidatos estão atualizados.
    
4. **Ranqueamento:** Descarta candidatos inválidos (ex: sem vagas) e corta a lista para o tamanho `N` necessário.
    
5. **Explicação via LLM:** Passo opcional para justificar o match (o sistema funciona normalmente sem esta etapa).
    

## 4. Pontos Chave e Resolução de Concorrência

Para evitar alocações indevidas devido ao atraso na atualização do índice de busca (eventual consistency), o sistema implementa mecanismos rigorosos:

- **Fonte da Verdade Isolada:** O Sistema de Origem aparece como uma caixa própria, atuando como a fonte da verdade. Ele recebe as consultas de ida e volta da etapa de revalidação e emite eventos de atualização para o índice do serviço de matching.
    
- **Prevenção de Dados Defasados:** Como demonstrado em simulações, se o Admin aloca uma vaga e cria uma nova necessidade imediatamente, o evento de atualização do índice pode ainda não ter sido processado. A etapa de **Revalidação em lote** resolve isso, checando diretamente na fonte da verdade e removendo candidatos defasados antes do ranqueamento final.
    
- **Alocação fora do matchmaking:** O matchmaking apenas recomenda. A revalidação reduz a chance de indicar um mentor sem vaga, mas não reserva nada; a reserva atômica (`"só aloca se vagas > 0"`) pertence ao serviço que aloca.
    

## 5. Algoritmo de Scoring

```
Score Total = (
  w_skills       * skills_overlap        # tags do pedido presentes nas skills do mentor
+ w_semantic     * semantic_similarity   # 0,55 * cosseno reescalado + 0,45 * RRF normalizado
+ (w_seniority   * seniority_fit         # anos de experiência vs. mínimo pedido
+  w_load        * mentor_load           # vagas livres / capacidade
+  w_availability* availability_fit      # horários (80%) + formato (20%)
  ) * atenuação                          # 0,35 se a aderência técnica < limiar, senão 1
) / soma dos pesos
```

**Pesos padrão** (fonte única em `ScoreWeights`; sobrescreva com `MATCH_WEIGHT_<CAMPO>`):

| Critério | Peso |
| --- | --- |
| skills_overlap | 0,30 |
| semantic_similarity | 0,35 |
| seniority_fit | 0,15 |
| mentor_load | 0,10 |
| availability_fit | 0,10 |

Idioma e formato não pontuam: são pré-filtros SQL.

## 6. Endpoints (v0.5.0)

| **Método** | **Endpoint** | **Descrição** |
| --- | --- | --- |
| GET | `/health` | Saúde do serviço e do banco |
| POST | `/events/mentors` | Ingestão idempotente e versionada de perfil de mentor |
| POST | `/match-requests` | Cria pedido de match (202, assíncrono, `Idempotency-Key`) |
| GET | `/match-requests/{id}` | Resultado ranqueado |
| GET | `/match-requests/{id}/discards` | Candidatos descartados na revalidação e motivo |
| POST | `/match-requests/{id}/feedback` | Aceite ou rejeição do mentor recomendado |
| GET | `/decisions/{mentor_id}` | Histórico de decisões do mentor, com pesos usados |

O contrato síncrono `POST /api/v1/matchmaking`, esperado pelo Mentorship, entra na próxima etapa.
