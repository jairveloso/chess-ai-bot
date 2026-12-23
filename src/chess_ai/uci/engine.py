"""Standard UCI protocol engine over stdin/stdout (Windows-safe with flush=True)."""

from __future__ import annotations

import argparse
import math
import sys
import threading
from pathlib import Path

import chess

from chess_ai.core.interfaces import Evaluator
from chess_ai.eval.heuristic import HeuristicEvaluator
from chess_ai.eval.neural import NeuralEvaluator
from chess_ai.search.alphabeta import MATE_SCORE, MATE_THRESHOLD, SearchEngine, SearchResult

ENGINE_NAME = "Chess AI Bot 0.1"
ENGINE_AUTHOR = "Jair Veloso"
DEFAULT_MAX_DEPTH = 64


def _format_score(score_cp: float) -> str:
    if abs(score_cp) >= MATE_THRESHOLD:
        plies = max(0.0, MATE_SCORE - abs(score_cp))
        moves_to_mate = max(1, math.ceil(plies / 2.0))
        signed = moves_to_mate if score_cp > 0 else -moves_to_mate
        return f"mate {signed}"
    return f"cp {int(round(score_cp))}"


def _parse_int_arg(tokens: list[str], index: int) -> int | None:
    if index + 1 >= len(tokens):
        return None
    try:
        return int(tokens[index + 1])
    except ValueError:
        return None


def compute_time_budget_ms(
    turn: chess.Color,
    wtime: int | None,
    btime: int | None,
    winc: int,
    binc: int,
    movestogo: int | None,
) -> float | None:
    """Compute move time budget in milliseconds from UCI clock parameters."""
    remaining = wtime if turn == chess.WHITE else btime
    if remaining is None:
        return None
    inc = winc if turn == chess.WHITE else binc
    divisor = (movestogo + 2) if (movestogo is not None and movestogo > 0) else 30
    allocated = (remaining / divisor) + (inc * 0.8)
    upper_bound = max(10.0, remaining * 0.5)
    return max(10.0, min(allocated, upper_bound))


class UCIEngine:
    """Handles UCI commands and runs SearchEngine on a background thread."""

    def __init__(self, evaluator: Evaluator | None = None) -> None:
        self._evaluator: Evaluator = evaluator if evaluator is not None else HeuristicEvaluator()
        self._engine = SearchEngine(self._evaluator)
        self._board = chess.Board()
        self._output_lock = threading.Lock()
        self._search_thread: threading.Thread | None = None

    def _send(self, message: str) -> None:
        with self._output_lock:
            print(message, flush=True)

    def _stop_and_join(self) -> None:
        thread = self._search_thread
        if thread is not None and thread.is_alive():
            self._engine.stop()
            thread.join(timeout=5.0)
        self._search_thread = None

    def _on_info(self, result: SearchResult) -> None:
        score_str = _format_score(result.score_cp)
        pv_str = " ".join(move.uci() for move in result.pv)
        time_ms = int(round(result.elapsed_ms))
        nps = int(round(result.nps))
        parts = [
            f"info depth {result.depth}",
            f"score {score_str}",
            f"nodes {result.nodes}",
            f"nps {nps}",
            f"time {time_ms}",
        ]
        if pv_str:
            parts.append(f"pv {pv_str}")
        self._send(" ".join(parts))

    def _run_search(
        self,
        board: chess.Board,
        max_depth: int,
        movetime_ms: float | None,
    ) -> None:
        result = self._engine.search(
            board,
            max_depth=max_depth,
            movetime_ms=movetime_ms,
            info_callback=self._on_info,
        )
        bestmove_uci = result.best_move.uci() if result.best_move is not None else "0000"
        self._send(f"bestmove {bestmove_uci}")

    def _handle_position(self, tokens: list[str]) -> None:
        self._stop_and_join()
        if len(tokens) < 2:
            return

        moves_idx: int | None = None
        if tokens[1] == "startpos":
            board = chess.Board()
            if len(tokens) > 2 and tokens[2] == "moves":
                moves_idx = 3
        elif tokens[1] == "fen":
            fen_parts: list[str] = []
            idx = 2
            while idx < len(tokens) and tokens[idx] != "moves":
                fen_parts.append(tokens[idx])
                idx += 1
            if not fen_parts:
                return
            try:
                board = chess.Board(" ".join(fen_parts))
            except ValueError:
                return
            if idx < len(tokens) and tokens[idx] == "moves":
                moves_idx = idx + 1
        else:
            return

        if moves_idx is not None:
            for move_uci in tokens[moves_idx:]:
                try:
                    move = chess.Move.from_uci(move_uci)
                except ValueError:
                    break
                if move in board.legal_moves:
                    board.push(move)
                else:
                    break

        self._board = board

    def _handle_go(self, tokens: list[str]) -> None:
        self._stop_and_join()

        depth: int | None = None
        movetime: int | None = None
        wtime: int | None = None
        btime: int | None = None
        winc = 0
        binc = 0
        movestogo: int | None = None

        i = 1
        while i < len(tokens):
            tok = tokens[i]
            if tok == "depth":
                val = _parse_int_arg(tokens, i)
                if val is not None:
                    depth = max(1, val)
                    i += 2
                    continue
            elif tok == "movetime":
                val = _parse_int_arg(tokens, i)
                if val is not None:
                    movetime = max(1, val)
                    i += 2
                    continue
            elif tok == "wtime":
                val = _parse_int_arg(tokens, i)
                if val is not None:
                    wtime = max(0, val)
                    i += 2
                    continue
            elif tok == "btime":
                val = _parse_int_arg(tokens, i)
                if val is not None:
                    btime = max(0, val)
                    i += 2
                    continue
            elif tok == "winc":
                val = _parse_int_arg(tokens, i)
                if val is not None:
                    winc = max(0, val)
                    i += 2
                    continue
            elif tok == "binc":
                val = _parse_int_arg(tokens, i)
                if val is not None:
                    binc = max(0, val)
                    i += 2
                    continue
            elif tok == "movestogo":
                val = _parse_int_arg(tokens, i)
                if val is not None:
                    movestogo = max(1, val)
                    i += 2
                    continue
            i += 1

        max_depth = depth if depth is not None else DEFAULT_MAX_DEPTH
        movetime_ms: float | None = float(movetime) if movetime is not None else None
        if movetime_ms is None and depth is None:
            movetime_ms = compute_time_budget_ms(
                self._board.turn,
                wtime,
                btime,
                winc,
                binc,
                movestogo,
            )
            if movetime_ms is None:
                max_depth = 4

        board_copy = self._board.copy()
        thread = threading.Thread(
            target=self._run_search,
            args=(board_copy, max_depth, movetime_ms),
            daemon=True,
        )
        self._search_thread = thread
        thread.start()

    def _handle_setoption(self, line: str) -> None:
        self._stop_and_join()
        tokens = line.strip().split()
        try:
            name_idx = tokens.index("name") + 1
        except ValueError:
            return

        if "value" in tokens[name_idx:]:
            val_kw_idx = tokens.index("value", name_idx)
            opt_name = " ".join(tokens[name_idx:val_kw_idx]).strip()
            raw_after_value = line.split(" value ", 1)[1].strip() if " value " in line else ""
        else:
            opt_name = " ".join(tokens[name_idx:]).strip()
            raw_after_value = ""

        if opt_name.lower() != "weights":
            return

        if not raw_after_value or raw_after_value.lower() in {"<empty>", "none", "heuristic"}:
            self._evaluator = HeuristicEvaluator()
            self._engine = SearchEngine(self._evaluator)
            self._send("info string Switched evaluator to HeuristicEvaluator")
            return

        try:
            self._evaluator = NeuralEvaluator(Path(raw_after_value))
            self._engine = SearchEngine(self._evaluator)
            self._send(f"info string Loaded neural weights from {raw_after_value}")
        except (OSError, ValueError) as exc:
            self._send(f"info string Failed to load weights '{raw_after_value}': {exc}")

    def handle_command(self, line: str) -> bool:
        """Process a single UCI line. Return False when the engine should exit."""
        tokens = line.strip().split()
        if not tokens:
            return True

        cmd = tokens[0]
        if cmd == "uci":
            self._send(f"id name {ENGINE_NAME}")
            self._send(f"id author {ENGINE_AUTHOR}")
            self._send("option name Weights type string default <empty>")
            self._send("uciok")
        elif cmd == "isready":
            self._send("readyok")
        elif cmd == "setoption":
            self._handle_setoption(line)
        elif cmd == "ucinewgame":
            self._stop_and_join()
            self._engine.clear_cache()
            self._board = chess.Board()
        elif cmd == "position":
            self._handle_position(tokens)
        elif cmd == "go":
            self._handle_go(tokens)
        elif cmd == "stop":
            self._stop_and_join()
        elif cmd == "quit":
            self._stop_and_join()
            return False

        return True

    def run(self) -> None:
        """Read UCI commands from stdin until EOF or quit."""
        for raw_line in sys.stdin:
            if not self.handle_command(raw_line):
                break
        self._stop_and_join()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chess AI Bot UCI engine.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional path to NNUE-lite .npz weights (defaults to HeuristicEvaluator).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point for the chess-ai-uci console script."""
    args = _build_parser().parse_args(argv)
    evaluator: Evaluator = (
        NeuralEvaluator(args.weights) if args.weights is not None else HeuristicEvaluator()
    )
    UCIEngine(evaluator=evaluator).run()


if __name__ == "__main__":
    main()
