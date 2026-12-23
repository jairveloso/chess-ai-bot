# AGENTS.md — Chess AI Bot (Alfa-Beta + NNUE-lite)

## Objetivo
Construir um motor de xadrez UCI autônomo usando busca Alfa-Beta + rede neural leve (NNUE-lite) em Python 3.11+, com pipeline automatizado de testes, arena de Elo, treino em GPU (Google Colab) e self-play com gating.

## Stack e Ferramentas Obrigatórias
- Gerenciador de pacotes: `uv` exclusivamente (`uv add`, `uv run`). Nunca usar `pip` direto.
- Bibliotecas principais: `python-chess`, `numpy`, `torch`, `onnxruntime`.
- Qualidade: `ruff` (lint + format), `mypy` (strict mode em `src/`), `pytest`.
- Protocolo de motor: UCI padrão via `stdin`/`stdout` (sempre usar `flush=True` no `stdout` para compatibilidade com Windows).
- Validação única multiplataforma: `uv run python scripts/check.py`.

## Regras de Arquitetura (Contratos Imutáveis)
1. **Desacoplamento Busca/Avaliação:** O módulo `search/` depende APENAS do protocolo `Evaluator` (`evaluate(board: chess.Board) -> float`, retornando centipawns do ponto de vista do lado a jogar). Nunca acoplar PyTorch diretamente na busca.
2. **Inferência Leve em CPU:** A avaliação neural em partida deve rodar via pesos exportados em `.npz` com soma esparsa em `numpy` (ou `onnxruntime`), nunca importando `torch` nem usando autograd durante a busca. Mantém compatibilidade estrita com o protocolo `Evaluator`.
3. **Encoding Determinístico:** `encoding.py` converte `chess.Board` em vetor binário de 768 posições (12 tipos de peça x 64 casas) sempre sob a perspectiva do lado a jogar. Qualquer mudança exige teste unitário de simetria.
4. **Treino Agnóstico a Hardware:** Todo script em `training/` deve aceitar `--device {cpu,cuda}`, `--max-samples` e `--epochs` via CLI, com flag `--smoke-test` que conclui em menos de 15 segundos na CPU.

## Fluxo de Trabalho Obrigatório
Antes de finalizar qualquer tarefa ou commit, garanta saída zero em:
`uv run python scripts/check.py`

## Proibições
- NUNCA executar treinos longos ou self-play pesado localmente durante desenvolvimento; use sempre `--smoke-test`.
- NUNCA remover ou enfraquecer testes táticos em `tests/test_search_tactics.py` para fazer o build passar.
- NUNCA commitar credenciais, `.env`, datasets grandes (`.pgn`, `.npz`) ou pesos (`.pt`, `.onnx`); mantê-los no `.gitignore`.

## Fases do Projeto (Uma por vez)
- **Fase 1 (Baseline + Automação):** Estrutura, `Evaluator` heurístico (material + PST), Negamax + Alfa-Beta + Quiescence + Transposition Table, interface UCI, suíte tática e `arena/` com cálculo de Elo.
- **Fase 2 (Pipeline Neural Supervisionado):** `encoding.py`, modelo PyTorch NNUE-lite (768 -> 256 -> 32 -> 1), `train.py` com `--smoke-test`, `export_onnx.py`, `NeuralEvaluator` e notebook disparador para Google Colab.
- **Fase 3 (Self-Play + Gating Automático):** Gerador de partidas em CPU usando aberturas variadas (`openings.epd`), replay buffer e gating automático (>55% de aproveitamento para promover novo campeão).
- **Fase 4 (Deploy Lichess):** Ponte `lichess-bot` apontando para o motor UCI.
