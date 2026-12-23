"""Negamax Alpha-Beta search engine with quiescence search and transposition table."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum

import chess
import chess.polyglot

from chess_ai.core.interfaces import Evaluator
from chess_ai.search.ordering import MAX_PLY, KillerTable, order_captures, order_moves

INF = 1_000_000.0
MATE_SCORE = 100_000.0
MATE_THRESHOLD = 90_000.0
_TIME_CHECK_MASK = 1023


class _SearchStopped(Exception):
    """Internal signal raised when the search time limit expires or stop() is called."""


class TTFlag(IntEnum):
    """Transposition table bound type."""

    EXACT = 0
    LOWERBOUND = 1
    UPPERBOUND = 2


@dataclass(slots=True)
class TTEntry:
    """Single entry in the bounded transposition table."""

    key: int
    depth: int
    score: float
    flag: TTFlag
    best_move: chess.Move | None


@dataclass(slots=True)
class SearchResult:
    """Structured output returned by SearchEngine.search()."""

    best_move: chess.Move | None
    score_cp: float
    depth: int
    nodes: int
    elapsed_ms: float
    nps: float
    pv: list[chess.Move]


def _to_tt_score(score: float, ply: int) -> float:
    if score >= MATE_THRESHOLD:
        return score + ply
    if score <= -MATE_THRESHOLD:
        return score - ply
    return score


def _from_tt_score(score: float, ply: int) -> float:
    if score >= MATE_THRESHOLD:
        return score - ply
    if score <= -MATE_THRESHOLD:
        return score + ply
    return score


class SearchEngine:
    """Iterative-deepening Negamax Alpha-Beta engine decoupled via Evaluator."""

    def __init__(self, evaluator: Evaluator, tt_size: int = 100_000) -> None:
        self._evaluator = evaluator
        self._tt_size = max(1, tt_size)
        self._tt: dict[int, TTEntry] = {}
        self._killers = KillerTable(MAX_PLY)
        self._nodes = 0
        self._stop_flag = False
        self._deadline: float | None = None

    def clear_cache(self) -> None:
        """Clear transposition table and killer move heuristics."""
        self._tt.clear()
        self._killers.clear()

    def stop(self) -> None:
        """Request early termination of an ongoing search."""
        self._stop_flag = True

    def _check_stop(self) -> None:
        if self._stop_flag:
            raise _SearchStopped
        if self._deadline is not None and time.perf_counter() >= self._deadline:
            raise _SearchStopped

    def _store_tt(
        self,
        key: int,
        depth: int,
        score: float,
        flag: TTFlag,
        best_move: chess.Move | None,
        ply: int,
    ) -> None:
        existing = self._tt.get(key)
        if existing is None and len(self._tt) >= self._tt_size:
            del self._tt[next(iter(self._tt))]
        if existing is None or depth >= existing.depth:
            self._tt[key] = TTEntry(
                key=key,
                depth=depth,
                score=_to_tt_score(score, ply),
                flag=flag,
                best_move=best_move,
            )

    def _is_draw(self, board: chess.Board, ply: int) -> bool:
        if ply <= 0:
            return False
        if board.is_insufficient_material():
            return True
        if board.halfmove_clock >= 4 and board.is_repetition(2):
            return True
        return board.halfmove_clock >= 100 and board.is_fifty_moves()

    def _quiescence(
        self,
        board: chess.Board,
        alpha: float,
        beta: float,
        ply: int,
    ) -> float:
        if (self._nodes & _TIME_CHECK_MASK) == 0:
            self._check_stop()
        self._nodes += 1

        if self._is_draw(board, ply):
            return 0.0
        if ply >= MAX_PLY:
            return self._evaluator.evaluate(board)

        in_check = board.is_check()
        if in_check:
            moves = list(board.legal_moves)
            if not moves:
                return -MATE_SCORE + ply
            ordered = order_moves(board, moves)
        else:
            stand_pat = self._evaluator.evaluate(board)
            if stand_pat >= beta:
                return beta
            if stand_pat > alpha:
                alpha = stand_pat

            tactical_moves = [
                m for m in board.legal_moves if board.is_capture(m) or m.promotion is not None
            ]
            if not tactical_moves:
                return stand_pat
            ordered = order_captures(board, tactical_moves)

        for move in ordered:
            board.push(move)
            score = -self._quiescence(board, -beta, -alpha, ply + 1)
            board.pop()

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score

        return alpha

    def _negamax(
        self,
        board: chess.Board,
        depth: int,
        alpha: float,
        beta: float,
        ply: int,
    ) -> float:
        if (self._nodes & _TIME_CHECK_MASK) == 0:
            self._check_stop()

        if self._is_draw(board, ply):
            return 0.0

        if depth <= 0 or ply >= MAX_PLY:
            return self._quiescence(board, alpha, beta, ply)

        self._nodes += 1

        alpha_orig = alpha
        key = chess.polyglot.zobrist_hash(board)
        tt_entry = self._tt.get(key)
        tt_move: chess.Move | None = None

        if tt_entry is not None:
            tt_move = tt_entry.best_move
            if tt_entry.depth >= depth and ply > 0:
                tt_score = _from_tt_score(tt_entry.score, ply)
                if tt_entry.flag == TTFlag.EXACT:
                    return tt_score
                if tt_entry.flag == TTFlag.LOWERBOUND:
                    if tt_score > alpha:
                        alpha = tt_score
                elif tt_entry.flag == TTFlag.UPPERBOUND and tt_score < beta:
                    beta = tt_score
                if alpha >= beta:
                    return tt_score

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            if board.is_check():
                return -MATE_SCORE + ply
            return 0.0

        ordered = order_moves(
            board,
            legal_moves,
            tt_move=tt_move,
            killers=self._killers.get(ply),
        )

        best_score = -INF
        best_move: chess.Move | None = ordered[0]

        for move in ordered:
            is_quiet = not board.is_capture(move) and move.promotion is None
            board.push(move)
            score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()

            if score > best_score:
                best_score = score
                best_move = move
            if score > alpha:
                alpha = score
            if alpha >= beta:
                if is_quiet:
                    self._killers.add(ply, move)
                break

        if best_score <= alpha_orig:
            flag = TTFlag.UPPERBOUND
        elif best_score >= beta:
            flag = TTFlag.LOWERBOUND
        else:
            flag = TTFlag.EXACT

        self._store_tt(key, depth, best_score, flag, best_move, ply)
        return best_score

    def _extract_pv(
        self,
        board: chess.Board,
        root_move: chess.Move,
        max_len: int,
    ) -> list[chess.Move]:
        pv: list[chess.Move] = []
        seen_keys: set[int] = set()
        sim = board.copy(stack=False)

        if not sim.is_legal(root_move):
            return pv

        seen_keys.add(chess.polyglot.zobrist_hash(sim))
        pv.append(root_move)
        sim.push(root_move)

        while len(pv) < max_len:
            key = chess.polyglot.zobrist_hash(sim)
            if key in seen_keys:
                break
            entry = self._tt.get(key)
            if entry is None or entry.best_move is None:
                break
            move = entry.best_move
            if not sim.is_legal(move):
                break
            seen_keys.add(key)
            pv.append(move)
            sim.push(move)

        return pv

    def search(
        self,
        board: chess.Board,
        max_depth: int = 4,
        movetime_ms: float | None = None,
        info_callback: Callable[[SearchResult], None] | None = None,
    ) -> SearchResult:
        """Run iterative deepening search and return the best move and statistics."""
        start_time = time.perf_counter()
        self._nodes = 0
        self._stop_flag = False
        self._deadline = start_time + (movetime_ms / 1000.0) if movetime_ms is not None else None
        self._killers.clear()

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            score = -MATE_SCORE if board.is_check() else 0.0
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return SearchResult(
                best_move=None,
                score_cp=score,
                depth=0,
                nodes=0,
                elapsed_ms=elapsed_ms,
                nps=0.0,
                pv=[],
            )

        best_move: chess.Move = legal_moves[0]
        best_score = 0.0
        completed_depth = 0
        best_pv: list[chess.Move] = [best_move]

        work_board = board.copy()
        root_key = chess.polyglot.zobrist_hash(work_board)
        target_depth = max(1, max_depth)

        for depth in range(1, target_depth + 1):
            try:
                if depth > 1:
                    self._check_stop()

                prev_deadline = self._deadline
                if depth == 1:
                    # Complete depth 1 unless stop() was explicitly requested.
                    self._deadline = None

                try:
                    score = self._negamax(work_board, depth, -INF, INF, 0)
                finally:
                    if depth == 1:
                        self._deadline = prev_deadline

                root_entry = self._tt.get(root_key)
                if (
                    root_entry is not None
                    and root_entry.best_move is not None
                    and work_board.is_legal(root_entry.best_move)
                ):
                    best_move = root_entry.best_move

                best_score = score
                completed_depth = depth
                best_pv = self._extract_pv(work_board, best_move, max_len=depth + 4)

                if info_callback is not None:
                    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                    nps = (self._nodes / (elapsed_ms / 1000.0)) if elapsed_ms > 0.0 else 0.0
                    info_callback(
                        SearchResult(
                            best_move=best_move,
                            score_cp=best_score,
                            depth=completed_depth,
                            nodes=self._nodes,
                            elapsed_ms=elapsed_ms,
                            nps=nps,
                            pv=list(best_pv),
                        )
                    )

                if abs(best_score) >= MATE_THRESHOLD:
                    # Found a forced mate; only stop early if mate is within current depth.
                    mate_plies = MATE_SCORE - abs(best_score)
                    if mate_plies <= depth:
                        break
            except _SearchStopped:
                break

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        nps = (self._nodes / (elapsed_ms / 1000.0)) if elapsed_ms > 0.0 else 0.0
        return SearchResult(
            best_move=best_move,
            score_cp=best_score,
            depth=completed_depth,
            nodes=self._nodes,
            elapsed_ms=elapsed_ms,
            nps=nps,
            pv=best_pv,
        )
