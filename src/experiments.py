"""
experiments.py – Framework do testowania hipotez projektu MCTS/Hex

Weryfikuje cztery hipotezy z konspektu:
  H1: UCT+RAVE osiągnie ≥65% win rate vs UCT-BASE
  H2: UCT+PW potrzebuje o 20-30% mniej czasu przy ±5% skuteczności
  H3: HEUR-BRIDGE osiągnie ≥35% win rate vs UCT+RAVE
  H4: Przewaga RAVE nad BASE jest większa na 7×7 niż 11×11

Użycie:
  python experiments.py               # pełna seria (≈długo)
  python experiments.py --quick       # tryb szybki (mało gier, małe budżety)
  python experiments.py --exp 1       # tylko eksperyment 1
  python experiments.py --exp 1 2     # eksperymenty 1 i 2
  python experiments.py --elo         # turniej ELO round-robin
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

# ── local imports ────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from board import Board
from agents import RandomAgent, BridgeAgent, MCTSAgent
from mcts_config import BasicConfig, RaveConfig, ProgWideConfig

# ── output directory ─────────────────────────────────────────────────────────
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

PLOT_STYLE = {
    "UCT-BASE":   "#2563eb",
    "UCT-RAVE":   "#16a34a",
    "UCT-PW":     "#d97706",
    "HEUR-BRIDGE":"#dc2626",
    "RANDOM":     "#9ca3af",
}


# ═══════════════════════════════════════════════════════════════════════════
# Data classes
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class GameResult:
    winner:      int           # 0=blue, 1=red
    n_moves:     int
    move_times:  list[float]   # per-move wall time [ms]
    move_agents: list[str]     # agent name that made each move (parallel to move_times)
    board_size:  int
    blue_agent:  str
    red_agent:   str


@dataclass
class MatchResult:
    blue_agent:  str
    red_agent:   str
    board_size:  int
    n_games:     int
    blue_wins:   int
    red_wins:    int
    avg_move_ms: float
    std_move_ms: float
    avg_n_moves: float
    games:       list[GameResult] = field(default_factory=list, repr=False)

    @property
    def blue_winrate(self) -> float:
        return self.blue_wins / self.n_games

    @property
    def red_winrate(self) -> float:
        return self.red_wins / self.n_games


# ═══════════════════════════════════════════════════════════════════════════
# Agent factory
# ═══════════════════════════════════════════════════════════════════════════

def make_agent(name: str, iterations: int = 1000):
    if name == "UCT-BASE":
        return MCTSAgent(BasicConfig(iterations=iterations))
    if name == "UCT-RAVE":
        return MCTSAgent(RaveConfig(iterations=iterations, k=500.0))
    if name == "UCT-PW":
        return MCTSAgent(ProgWideConfig(iterations=iterations, k=1.5, alpha=0.5))
    if name == "HEUR-BRIDGE":
        return BridgeAgent()
    if name == "RANDOM":
        return RandomAgent()
    raise ValueError(f"Unknown agent: {name}")


# ═══════════════════════════════════════════════════════════════════════════
# Single game runner
# ═══════════════════════════════════════════════════════════════════════════

def play_game(
    board_size: int,
    blue_agent,
    red_agent,
    blue_name: str,
    red_name: str,
) -> GameResult:
    from constants import PLAYER_BLUE, PLAYER_RED

    board   = Board(board_size)
    agents  = [blue_agent, red_agent]
    player  = PLAYER_BLUE
    n_moves = 0
    move_times: list[float] = []
    move_agents: list[str]  = []
    last_opp: Optional[int] = None

    while True:
        mover_name = blue_name if player == PLAYER_BLUE else red_name

        t0   = time.perf_counter()
        move = agents[player].select_move(board, player, last_opp)
        dt   = (time.perf_counter() - t0) * 1000   # ms

        if move is None or not board.make_move(player, move):
            # fallback: random empty cell
            empties = list(board.empty_cells())
            if not empties:
                break
            move = random.choice(empties)
            board.make_move(player, move)

        move_times.append(dt)
        move_agents.append(mover_name)
        n_moves += 1
        last_opp = move

        if board.check_win(player):
            return GameResult(
                winner=player,
                n_moves=n_moves,
                move_times=move_times,
                move_agents=move_agents,
                board_size=board_size,
                blue_agent=blue_name,
                red_agent=red_name,
            )

        player ^= 1


# ═══════════════════════════════════════════════════════════════════════════
# Match runner (N games, alternating sides)
# ═══════════════════════════════════════════════════════════════════════════

def run_match(
    agent_a_name: str,
    agent_b_name: str,
    board_size:   int,
    n_games:      int,
    iterations:   int,
    verbose:      bool = True,
) -> MatchResult:
    """Run n_games between two agents. Agents swap sides every other game."""

    all_times: list[float] = []
    all_n_moves: list[int] = []
    a_wins = 0   # wins of agent_a  (reported as blue_wins)
    b_wins = 0   # wins of agent_b  (reported as red_wins)
    games: list[GameResult] = []

    for i in range(n_games):
        # alternate who plays blue to reduce first-mover bias
        if i % 2 == 0:
            blue_name, red_name = agent_a_name, agent_b_name
        else:
            blue_name, red_name = agent_b_name, agent_a_name

        blue_agent = make_agent(blue_name, iterations)
        red_agent  = make_agent(red_name,  iterations)

        result = play_game(board_size, blue_agent, red_agent, blue_name, red_name)
        games.append(result)

        # count the win by AGENT, not by board side — sides alternate each game,
        # so counting by side would mix the two agents (and bake in first-mover bias).
        winner_name = result.blue_agent if result.winner == 0 else result.red_agent
        if winner_name == agent_a_name:
            a_wins += 1
        else:
            b_wins += 1

        all_times.extend(result.move_times)
        all_n_moves.append(result.n_moves)

        if verbose:
            w = "BLUE" if result.winner == 0 else "RED"
            print(
                f"  game {i+1:3d}/{n_games}  winner={w} ({result.blue_agent if result.winner==0 else result.red_agent})"
                f"  moves={result.n_moves}  avg_ms={np.mean(result.move_times):.1f}"
            )

    return MatchResult(
        blue_agent=agent_a_name,
        red_agent=agent_b_name,
        board_size=board_size,
        n_games=n_games,
        blue_wins=a_wins,
        red_wins=b_wins,
        avg_move_ms=float(np.mean(all_times)),
        std_move_ms=float(np.std(all_times)),
        avg_n_moves=float(np.mean(all_n_moves)),
        games=games,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Statistical helpers
# ═══════════════════════════════════════════════════════════════════════════

def proportion_test(wins: int, n: int, p0: float) -> dict:
    """One-sided z-test: H0: p <= p0, H1: p > p0"""
    p_hat = wins / n
    se    = np.sqrt(p0 * (1 - p0) / n)
    z     = (p_hat - p0) / se
    p_val = stats.norm.sf(z)           # one-sided
    from statsmodels.stats.proportion import proportion_confint as _pci
    ci_lo, ci_hi = _pci(wins, n, alpha=0.05, method="wilson")
    return {
        "wins": wins, "n": n, "win_rate": p_hat,
        "H0_threshold": p0,
        "z_stat": round(z, 4),
        "p_value": round(p_val, 6),
        "reject_H0": p_val < 0.05,
        "ci_95": (round(ci_lo, 4), round(ci_hi, 4)),
    }


def time_ttest(times_a: list[float], times_b: list[float]) -> dict:
    """Welch's t-test for difference in mean move times."""
    t, p = stats.ttest_ind(times_a, times_b, equal_var=False)
    rel_diff = (np.mean(times_b) - np.mean(times_a)) / np.mean(times_a) * 100
    return {
        "mean_a_ms": round(np.mean(times_a), 3),
        "mean_b_ms": round(np.mean(times_b), 3),
        "relative_diff_pct": round(rel_diff, 2),
        "t_stat": round(t, 4),
        "p_value": round(p, 6),
    }


def anova_test(groups: dict[str, list[float]]) -> dict:
    """One-way ANOVA across board sizes."""
    f, p = stats.f_oneway(*groups.values())
    return {
        "group_means": {k: round(float(np.mean(v)), 4) for k, v in groups.items()},
        "F_stat": round(f, 4),
        "p_value": round(p, 6),
        "reject_H0": p < 0.05,
    }


# ═══════════════════════════════════════════════════════════════════════════
# ELO calculation
# ═══════════════════════════════════════════════════════════════════════════

def compute_elo(match_results: list[MatchResult], k: float = 32.0) -> dict[str, float]:
    """Compute ELO ratings from a list of match results."""
    ratings: dict[str, float] = {}

    def get_rating(name):
        return ratings.setdefault(name, 1500.0)

    for mr in match_results:
        for game in mr.games:
            a = game.blue_agent
            b = game.red_agent
            ra, rb = get_rating(a), get_rating(b)
            ea = 1 / (1 + 10 ** ((rb - ra) / 400))
            eb = 1 - ea
            sa = 1.0 if game.winner == 0 else 0.0
            sb = 1.0 - sa
            ratings[a] = ra + k * (sa - ea)
            ratings[b] = rb + k * (sb - eb)

    return dict(sorted(ratings.items(), key=lambda x: -x[1]))


# ═══════════════════════════════════════════════════════════════════════════
# Plots
# ═══════════════════════════════════════════════════════════════════════════

def _agent_color(name: str) -> str:
    return PLOT_STYLE.get(name, "#6b7280")


def plot_winrates(
    results: list[MatchResult],
    title: str,
    filename: str,
    hypothesis_threshold: Optional[float] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))

    labels, win_rates, ci_los, ci_his, colors = [], [], [], [], []
    for mr in results:
        # win rate of the "challenger" (second agent) against the "baseline" (first agent)
        challenger = mr.red_agent
        wr = mr.red_winrate
        wins = mr.red_wins
        from statsmodels.stats.proportion import proportion_confint as _pci2
        ci_lo, ci_hi = _pci2(wins, mr.n_games, alpha=0.05, method="wilson")
        label = f"{challenger}\nvs {mr.blue_agent}\n({mr.board_size}×{mr.board_size})"
        labels.append(label)
        win_rates.append(wr)
        ci_los.append(wr - ci_lo)
        ci_his.append(ci_hi - wr)
        colors.append(_agent_color(challenger))

    x = np.arange(len(labels))
    bars = ax.bar(x, win_rates, color=colors, alpha=0.82, width=0.55,
                  yerr=[ci_los, ci_his], capsize=6, error_kw={"linewidth": 1.5})

    if hypothesis_threshold is not None:
        ax.axhline(hypothesis_threshold, color="#ef4444", linestyle="--", linewidth=1.8,
                   label=f"Próg hipotezy ({hypothesis_threshold:.0%})")
        ax.legend(fontsize=10)

    ax.axhline(0.5, color="#6b7280", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Win rate (challenger)", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))

    for bar, wr in zip(bars, win_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.025,
                f"{wr:.1%}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.tight_layout()
    path = OUT / filename
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  → wykres: {path}")


def plot_time_comparison(
    base_times: list[float],
    pw_times: list[float],
    filename: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # --- boxplot ---
    ax = axes[0]
    bp = ax.boxplot(
        [base_times, pw_times],
        tick_labels=["UCT-BASE", "UCT-PW"],
        patch_artist=True,
        medianprops={"color": "white", "linewidth": 2},
    )
    for patch, color in zip(bp["boxes"], [_agent_color("UCT-BASE"), _agent_color("UCT-PW")]):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax.set_ylabel("Czas na ruch [ms]", fontsize=11)
    ax.set_title("Rozkład czasów per ruch", fontsize=12)

    # --- histogram ---
    ax = axes[1]
    ax.hist(base_times, bins=30, alpha=0.65, color=_agent_color("UCT-BASE"), label="UCT-BASE")
    ax.hist(pw_times,   bins=30, alpha=0.65, color=_agent_color("UCT-PW"),   label="UCT-PW")
    ax.set_xlabel("Czas na ruch [ms]", fontsize=11)
    ax.set_ylabel("Liczba ruchów", fontsize=11)
    ax.set_title("Histogram czasów", fontsize=12)
    ax.legend()

    plt.suptitle("H2: UCT-PW vs UCT-BASE – porównanie czasów", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = OUT / filename
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  → wykres: {path}")


def plot_board_size_effect(
    rave_advantages: dict[str, float],   # board_size_str -> win_rate of RAVE
    filename: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sizes = list(rave_advantages.keys())
    values = list(rave_advantages.values())
    colors = [_agent_color("UCT-RAVE")] * len(sizes)
    bars = ax.bar(sizes, values, color=colors, alpha=0.82, width=0.45)
    ax.axhline(0.5, color="#6b7280", linestyle=":", linewidth=1.2, alpha=0.7, label="50% (brak różnicy)")
    ax.axhline(0.65, color="#ef4444", linestyle="--", linewidth=1.5, label="Próg H1 (65%)")
    ax.axhline(0.70, color="#f97316", linestyle="-.", linewidth=1.5, label="Próg H4 na 7×7 (70%)")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015,
                f"{v:.1%}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylabel("Win rate UCT-RAVE vs UCT-BASE", fontsize=11)
    ax.set_xlabel("Rozmiar planszy", fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.set_title("H4: Wpływ rozmiaru planszy na przewagę RAVE", fontsize=13, fontweight="bold", pad=10)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = OUT / filename
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  → wykres: {path}")


def plot_elo(elo_ratings: dict[str, float], filename: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    names  = list(elo_ratings.keys())
    scores = list(elo_ratings.values())
    colors = [_agent_color(n) for n in names]
    bars = ax.barh(names[::-1], scores[::-1], color=colors[::-1], alpha=0.85)
    for bar, score in zip(bars, scores[::-1]):
        ax.text(score + 5, bar.get_y() + bar.get_height() / 2,
                f"{score:.0f}", va="center", fontsize=10, fontweight="bold")
    ax.set_xlabel("Rating ELO", fontsize=11)
    ax.set_title("Ranking ELO – turniej round-robin", fontsize=13, fontweight="bold")
    ax.axvline(1500, color="#6b7280", linestyle=":", linewidth=1.2, alpha=0.7)
    plt.tight_layout()
    path = OUT / filename
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  → wykres: {path}")


def plot_game_length(results: list[MatchResult], filename: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    data, labels_plot, colors_plot = [], [], []
    for mr in results:
        lengths = [g.n_moves for g in mr.games]
        label = f"{mr.blue_agent}\nvs {mr.red_agent}"
        data.append(lengths)
        labels_plot.append(label)
        colors_plot.append(_agent_color(mr.blue_agent))
    bp = ax.boxplot(data, tick_labels=labels_plot, patch_artist=True,
                    medianprops={"color": "white", "linewidth": 2})
    for patch, color in zip(bp["boxes"], colors_plot):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_ylabel("Liczba ruchów w grze", fontsize=11)
    ax.set_title("Długość gier dla różnych par agentów", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = OUT / filename
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  → wykres: {path}")


# ═══════════════════════════════════════════════════════════════════════════
# Save helpers
# ═══════════════════════════════════════════════════════════════════════════

def save_csv(rows: list[dict], filename: str) -> None:
    if not rows:
        return
    path = OUT / filename
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"  → CSV: {path}")


def save_json(data: dict, filename: str) -> None:
    path = OUT / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    print(f"  → JSON: {path}")


def match_to_row(mr: MatchResult) -> dict:
    return {
        "blue_agent": mr.blue_agent, "red_agent": mr.red_agent,
        "board_size": mr.board_size, "n_games": mr.n_games,
        "blue_wins": mr.blue_wins, "red_wins": mr.red_wins,
        "blue_winrate": round(mr.blue_winrate, 4),
        "red_winrate": round(mr.red_winrate, 4),
        "avg_move_ms": round(mr.avg_move_ms, 3),
        "std_move_ms": round(mr.std_move_ms, 3),
        "avg_n_moves": round(mr.avg_n_moves, 1),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Experiment definitions
# ═══════════════════════════════════════════════════════════════════════════

def exp1_rave_vs_base(n_games: int, iterations: int, board_size: int = 11) -> None:
    """H1: UCT+RAVE osiągnie ≥65% win rate vs UCT-BASE (plansza 11×11, 10k sym.)"""
    print(f"\n{'='*60}")
    print(f"EKSPERYMENT 1 – H1: RAVE vs BASE  (size={board_size}, iter={iterations}, n={n_games})")
    print('='*60)

    mr = run_match("UCT-BASE", "UCT-RAVE", board_size, n_games, iterations)

    stat = proportion_test(mr.red_wins, mr.n_games, p0=0.65)
    print(f"\n  UCT-RAVE win rate: {mr.red_winrate:.1%}  (wins {mr.red_wins}/{mr.n_games})")
    print(f"  Test H1 (p > 0.65):  z={stat['z_stat']:.3f}  p={stat['p_value']:.4f}  reject={stat['reject_H0']}")
    print(f"  95% CI: [{stat['ci_95'][0]:.3f}, {stat['ci_95'][1]:.3f}]")

    save_csv([match_to_row(mr)], "exp1_rave_vs_base.csv")
    save_json({"match": match_to_row(mr), "hypothesis_test": stat}, "exp1_rave_vs_base.json")
    plot_winrates([mr], "H1: UCT-RAVE vs UCT-BASE", "exp1_winrate.png", hypothesis_threshold=0.65)
    plot_game_length([mr], "exp1_game_length.png")


def exp2_pw_vs_base(n_games: int, iterations: int, board_size: int = 11) -> None:
    """H2: UCT+PW potrzebuje 20-30% mniej czasu przy ±5% skuteczności."""
    print(f"\n{'='*60}")
    print(f"EKSPERYMENT 2 – H2: PW vs BASE  (size={board_size}, iter={iterations}, n={n_games})")
    print('='*60)

    mr = run_match("UCT-BASE", "UCT-PW", board_size, n_games, iterations)

    # split move times by the agent that actually made each move (sides alternate)
    base_times = [t for g in mr.games for t, a in zip(g.move_times, g.move_agents)
                  if a == "UCT-BASE"]
    pw_times   = [t for g in mr.games for t, a in zip(g.move_times, g.move_agents)
                  if a == "UCT-PW"]

    time_stat   = time_ttest(base_times, pw_times)
    effect_stat = proportion_test(mr.red_wins, mr.n_games, p0=0.45)   # H0: PW ≤ 45%

    print(f"\n  UCT-PW  win rate : {mr.red_winrate:.1%}")
    print(f"  UCT-BASE avg ms  : {time_stat['mean_a_ms']:.2f}")
    print(f"  UCT-PW   avg ms  : {time_stat['mean_b_ms']:.2f}")
    print(f"  Rel. time diff   : {time_stat['relative_diff_pct']:+.1f}%  (target: -20 to -30%)")
    print(f"  t-test: t={time_stat['t_stat']:.3f}  p={time_stat['p_value']:.4f}")

    save_csv([match_to_row(mr)], "exp2_pw_vs_base.csv")
    save_json({
        "match": match_to_row(mr),
        "time_test": time_stat,
        "effectiveness_test": effect_stat,
    }, "exp2_pw_vs_base.json")
    plot_winrates([mr], "H2: UCT-PW vs UCT-BASE", "exp2_winrate.png")
    plot_time_comparison(base_times, pw_times, "exp2_times.png")


def exp3_bridge_vs_rave(n_games: int, iterations: int, board_size: int = 11) -> None:
    """H3: HEUR-BRIDGE osiągnie ≥35% win rate vs UCT+RAVE."""
    print(f"\n{'='*60}")
    print(f"EKSPERYMENT 3 – H3: HEUR-BRIDGE vs UCT-RAVE  (size={board_size}, n={n_games})")
    print('='*60)

    mr = run_match("UCT-RAVE", "HEUR-BRIDGE", board_size, n_games, iterations)

    stat = proportion_test(mr.red_wins, mr.n_games, p0=0.35)
    print(f"\n  HEUR-BRIDGE win rate: {mr.red_winrate:.1%}  (wins {mr.red_wins}/{mr.n_games})")
    print(f"  Test H3 (p > 0.35):  z={stat['z_stat']:.3f}  p={stat['p_value']:.4f}  reject={stat['reject_H0']}")
    print(f"  95% CI: [{stat['ci_95'][0]:.3f}, {stat['ci_95'][1]:.3f}]")

    save_csv([match_to_row(mr)], "exp3_bridge_vs_rave.csv")
    save_json({"match": match_to_row(mr), "hypothesis_test": stat}, "exp3_bridge_vs_rave.json")
    plot_winrates([mr], "H3: HEUR-BRIDGE vs UCT-RAVE", "exp3_winrate.png", hypothesis_threshold=0.35)


def exp4_board_size_effect(n_games: int, iterations: int) -> None:
    """H4: Przewaga RAVE nad BASE jest większa na 7×7 niż na 11×11."""
    print(f"\n{'='*60}")
    print(f"EKSPERYMENT 4 – H4: Wpływ rozmiaru planszy  (iter={iterations}, n={n_games} per size)")
    print('='*60)

    sizes   = [7, 9, 11]
    results = []
    rave_wr = {}

    for sz in sizes:
        print(f"\n  --- plansza {sz}×{sz} ---")
        mr = run_match("UCT-BASE", "UCT-RAVE", sz, n_games, iterations)
        results.append(mr)
        rave_wr[f"{sz}×{sz}"] = mr.red_winrate

    # ANOVA on RAVE win/loss (by agent, not by board side) across sizes
    groups = {
        f"{sz}×{sz}": [
            1 if (g.blue_agent if g.winner == 0 else g.red_agent) == "UCT-RAVE" else 0
            for g in r.games
        ]
        for sz, r in zip(sizes, results)
    }
    anova  = anova_test(groups)

    print(f"\n  Win rates RAVE per size: { {k: f'{v:.1%}' for k, v in rave_wr.items()} }")
    print(f"  ANOVA: F={anova['F_stat']:.3f}  p={anova['p_value']:.4f}  reject={anova['reject_H0']}")
    diff_7_11 = rave_wr['7×7'] - rave_wr['11×11']
    print(f"  Różnica 7×7 vs 11×11: {diff_7_11:+.1%}  (H4 oczekuje >0)")

    rows = [match_to_row(r) for r in results]
    save_csv(rows, "exp4_board_sizes.csv")
    save_json({"matches": rows, "rave_winrates": rave_wr, "anova": anova,
               "diff_7x7_minus_11x11": round(diff_7_11, 4)}, "exp4_board_sizes.json")
    plot_board_size_effect(rave_wr, "exp4_board_size_effect.png")
    plot_game_length(results, "exp4_game_lengths.png")


def exp5_elo_tournament(n_games: int, iterations: int, board_size: int = 9) -> None:
    """Eksperyment 5 – turniej round-robin wszystkich agentów, ranking ELO."""
    print(f"\n{'='*60}")
    print(f"EKSPERYMENT 5 – Turniej ELO round-robin  (size={board_size}, iter={iterations})")
    print('='*60)

    agents = ["UCT-BASE", "UCT-RAVE", "UCT-PW", "HEUR-BRIDGE"]
    all_results: list[MatchResult] = []

    pairs = [(a, b) for i, a in enumerate(agents) for b in agents[i+1:]]
    for a, b in pairs:
        print(f"\n  {a} vs {b}")
        mr = run_match(a, b, board_size, n_games, iterations)
        all_results.append(mr)

    elo = compute_elo(all_results)
    print("\n  ELO ratings:")
    for name, rating in elo.items():
        print(f"    {name:<15} {rating:.0f}")

    rows = [match_to_row(mr) for mr in all_results]
    save_csv(rows, "exp5_elo_tournament.csv")
    save_json({"matches": rows, "elo_ratings": elo}, "exp5_elo_tournament.json")
    plot_elo(elo, "exp5_elo_ratings.png")
    plot_winrates(all_results, "Turniej round-robin – win rates", "exp5_winrates.png")


# ═══════════════════════════════════════════════════════════════════════════
# Summary report
# ═══════════════════════════════════════════════════════════════════════════

def print_summary() -> None:
    """Load all JSON results and print a formatted summary."""
    print(f"\n{'='*60}")
    print("PODSUMOWANIE HIPOTEZ")
    print('='*60)

    hypothesis_files = {
        "H1 (RAVE ≥65% vs BASE)":    "exp1_rave_vs_base.json",
        "H2 (PW szybsze o 20-30%)":  "exp2_pw_vs_base.json",
        "H3 (Bridge ≥35% vs RAVE)":  "exp3_bridge_vs_rave.json",
        "H4 (RAVE lepsza na 7×7)":   "exp4_board_sizes.json",
    }

    for label, fname in hypothesis_files.items():
        path = OUT / fname
        if not path.exists():
            print(f"  {label}: brak danych (nie uruchomiono eksperymentu)")
            continue
        with open(path) as f:
            data = json.load(f)

        # H1, H3: hypothesis_test.reject_H0
        # H2: time_test (check relative diff)
        # H4: anova.reject_H0 + diff_7x7_minus_11x11 > 0
        if "hypothesis_test" in data:
            ht = data["hypothesis_test"]
            confirmed = ht.get("reject_H0", "?")
            wr = ht.get("win_rate", "?")
            detail = f"win_rate={wr:.1%}  p={ht.get('p_value','?')}"
        elif "time_test" in data:
            tt = data["time_test"]
            diff = tt.get("relative_diff_pct", 0)
            confirmed = -30 <= diff <= -20
            detail = f"rel_diff={diff:+.1f}%  (target: -20 to -30%)"
        elif "anova" in data:
            anova = data["anova"]
            diff = data.get("diff_7x7_minus_11x11", 0)
            confirmed = anova.get("reject_H0", False) and diff > 0
            detail = f"ANOVA p={anova.get('p_value','?')}  diff_7v11={diff:+.0%}"
        else:
            confirmed = "?"
            detail = str(data)

        status = "✓ POTWIERDZONA" if confirmed is True else ("✗ ODRZUCONA" if confirmed is False else "–")
        print(f"  {label:35s}  {status}  ({detail})")


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

QUICK = {
    "n_games": 10,
    "iterations": 100,
    "board_size": 7,
}

FULL = {
    "n_games": 100,
    "iterations": 1000,
    "board_size": 11,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hex MCTS – framework testowania hipotez",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--quick",      action="store_true",  help="Szybki tryb (małe budżety)")
    parser.add_argument("--exp",        nargs="*", type=int,  help="Które eksperymenty uruchomić (1-5); domyślnie wszystkie")
    parser.add_argument("--n-games",    type=int, default=None, help="Nadpisz liczbę gier")
    parser.add_argument("--iterations", type=int, default=None, help="Nadpisz liczbę symulacji MCTS")
    parser.add_argument("--board-size", type=int, default=None, help="Nadpisz rozmiar planszy (dla exp 1-3,5)")
    parser.add_argument("--summary",    action="store_true",  help="Tylko podsumowanie istniejących wyników")
    args = parser.parse_args()

    if args.summary:
        print_summary()
        return

    cfg = QUICK if args.quick else FULL
    if args.n_games    is not None: cfg["n_games"]    = args.n_games
    if args.iterations is not None: cfg["iterations"] = args.iterations
    if args.board_size is not None: cfg["board_size"] = args.board_size

    exps = set(args.exp) if args.exp else {1, 2, 3, 4, 5}

    print(f"\nKonfiguracja: {cfg}")
    print(f"Uruchamiane eksperymenty: {sorted(exps)}")
    print(f"Wyniki → {OUT}/\n")

    t_start = time.time()

    if 1 in exps:
        exp1_rave_vs_base(cfg["n_games"], cfg["iterations"], cfg["board_size"])
    if 2 in exps:
        exp2_pw_vs_base(cfg["n_games"], cfg["iterations"], cfg["board_size"])
    if 3 in exps:
        exp3_bridge_vs_rave(cfg["n_games"], cfg["iterations"], cfg["board_size"])
    if 4 in exps:
        exp4_board_size_effect(cfg["n_games"], cfg["iterations"])
    if 5 in exps:
        exp5_elo_tournament(cfg["n_games"], cfg["iterations"],
                            board_size=min(cfg["board_size"], 9))

    print_summary()
    print(f"\nCzas łączny: {time.time() - t_start:.1f}s")
    print(f"Pliki wynikowe: {OUT}/")


if __name__ == "__main__":
    main()