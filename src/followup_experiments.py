"""
followup_experiments.py - dodatkowe serie, ktore wzmacniaja raport.

Wyniki zapisywane do src/results_followup/ (NIE nadpisuja src/results/).

A) Sweep Progressive Widening (H2): PW vs BASE dla wielu (k, alpha) -
   mapuje krzywa czas <-> sila, sprawdza czy jakies ustawienie trafia w cel H2.
B) H4 przy niskim budzecie: RAVE vs BASE na 7x7/9x9/11x11 dla budzetow
   100 i 300 symulacji (+ 1000 z glownej serii) - przewaga RAVE vs rozmiar
   planszy bez efektu sufitowego.

Uzycie:  python followup_experiments.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from agents      import MCTSAgent
from mcts_config import BasicConfig, RaveConfig, ProgWideConfig
from experiments import play_game, run_match, proportion_test

OUT = Path(__file__).parent / "results_followup"
OUT.mkdir(exist_ok=True)
MAIN = Path(__file__).parent / "results"

C_BASE = "#2563eb"
C_PW   = "#d97706"
C_RAVE = "#16a34a"


# ---------------------------------------------------------------------------
# custom match runner (counts wins by AGENT, splits times by agent)
# ---------------------------------------------------------------------------

def custom_match(agent_a, name_a, agent_b, name_b, size, n_games):
    """Alternate sides each game; return per-agent wins and move times."""
    a_wins = 0
    games = []
    for i in range(n_games):
        if i % 2 == 0:
            blue, blue_name, red, red_name = agent_a, name_a, agent_b, name_b
        else:
            blue, blue_name, red, red_name = agent_b, name_b, agent_a, name_a
        res = play_game(size, blue, red, blue_name, red_name)
        games.append(res)
        winner_name = res.blue_agent if res.winner == 0 else res.red_agent
        if winner_name == name_a:
            a_wins += 1
    times_a = [t for g in games for t, a in zip(g.move_times, g.move_agents) if a == name_a]
    times_b = [t for g in games for t, a in zip(g.move_times, g.move_agents) if a == name_b]
    return a_wins, games, times_a, times_b


# ═══════════════════════════════════════════════════════════════════════════
# A) Progressive Widening sweep  (H2)
# ═══════════════════════════════════════════════════════════════════════════

def pw_sweep(n_games=100, iterations=1000, board_size=9):
    print(f"\n{'='*64}\nSWEEP PW (H2)  size={board_size}, iter={iterations}, n={n_games}\n{'='*64}", flush=True)

    # (k, alpha) from very aggressive widening to mild
    combos = [
        (1.0, 0.4),
        (1.5, 0.4),
        (1.5, 0.5),   # current default
        (2.0, 0.5),
        (3.0, 0.5),
        (1.5, 0.6),
    ]

    rows = []
    base_agent = MCTSAgent(BasicConfig(iterations=iterations))
    for k, alpha in combos:
        pw_agent = MCTSAgent(ProgWideConfig(iterations=iterations, k=k, alpha=alpha))
        allowed_root = int(k * (iterations ** alpha))   # children allowed at root after `iterations` visits
        t0 = time.perf_counter()
        pw_wins, _games, pw_times, base_times = custom_match(
            pw_agent, "UCT-PW", base_agent, "UCT-BASE", board_size, n_games)
        dt = time.perf_counter() - t0

        pw_wr      = pw_wins / n_games
        pw_mean    = float(np.mean(pw_times))
        base_mean  = float(np.mean(base_times))
        time_saving = (base_mean - pw_mean) / base_mean * 100.0   # % faster than BASE
        rows.append({
            "k": k, "alpha": alpha, "allowed_root_at_iter": allowed_root,
            "pw_winrate": round(pw_wr, 4),
            "pw_mean_ms": round(pw_mean, 3),
            "base_mean_ms": round(base_mean, 3),
            "time_saving_pct": round(time_saving, 2),
        })
        print(f"  k={k:<4} a={alpha}  root<= {allowed_root:<4}  "
              f"PW win={pw_wr:5.0%}  PW {pw_mean:6.1f}ms vs BASE {base_mean:6.1f}ms  "
              f"saving={time_saving:5.1f}%  ({dt:.0f}s)", flush=True)

    # save table
    with open(OUT / "pw_sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    with open(OUT / "pw_sweep.json", "w", encoding="utf-8") as f:
        json.dump({"board_size": board_size, "iterations": iterations,
                   "n_games": n_games, "results": rows}, f, indent=2, ensure_ascii=False)

    # plot: time saving vs win rate, with H2 target box
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    xs = [r["time_saving_pct"] for r in rows]
    ys = [r["pw_winrate"] * 100 for r in rows]
    ax.axhspan(45, 55, color="#9ca3af", alpha=0.18)
    ax.axvspan(20, 30, color="#9ca3af", alpha=0.18)
    ax.add_patch(plt.Rectangle((20, 45), 10, 10, fill=True, color="#22c55e", alpha=0.28,
                               label="Cel H2 (oszcz. 20-30% i skutecznosc 45-55%)"))
    ax.scatter(xs, ys, s=120, color=C_PW, edgecolor="black", zorder=5)
    for r, x, y in zip(rows, xs, ys):
        ax.annotate(f"k={r['k']}, a={r['alpha']}", (x, y),
                    textcoords="offset points", xytext=(8, 6), fontsize=9)
    ax.axhline(50, color="#6b7280", linestyle=":", linewidth=1)
    ax.set_xlabel("Oszczednosc czasu PW wzgledem BASE [%]", fontsize=11)
    ax.set_ylabel("Win rate PW vs BASE [%]", fontsize=11)
    ax.set_title("H2: kompromis czas <-> sila dla Progressive Widening", fontsize=13, fontweight="bold")
    ax.set_ylim(-3, 100)
    ax.legend(fontsize=9, loc="upper left")
    plt.tight_layout()
    plt.savefig(OUT / "pw_sweep_tradeoff.png", dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  -> {OUT/'pw_sweep_tradeoff.png'}", flush=True)
    return rows


# ═══════════════════════════════════════════════════════════════════════════
# B) H4 at lower simulation budgets
# ═══════════════════════════════════════════════════════════════════════════

def h4_low_budget(n_games=100, budgets=(100, 300), sizes=(7, 9, 11)):
    print(f"\n{'='*64}\nH4 NISKI BUDZET  budzety={budgets}, sizes={sizes}, n={n_games}\n{'='*64}", flush=True)

    data = {}   # budget -> {size_str: rave_winrate}
    rows = []
    for budget in budgets:
        data[budget] = {}
        for sz in sizes:
            mr = run_match("UCT-BASE", "UCT-RAVE", sz, n_games, budget, verbose=False)
            wr = mr.red_winrate     # red_agent = UCT-RAVE (fixed harness counts by agent)
            data[budget][f"{sz}x{sz}"] = wr
            rows.append({"budget": budget, "board_size": sz, "n_games": n_games,
                         "rave_winrate": round(wr, 4),
                         "rave_wins": mr.red_wins,
                         "avg_move_ms": round(mr.avg_move_ms, 2),
                         "avg_n_moves": round(mr.avg_n_moves, 1)})
            print(f"  budget={budget:<4} {sz}x{sz}  RAVE win={wr:5.0%} ({mr.red_wins}/{n_games})", flush=True)

    # pull in the 1000-sim results from the main run, if available
    main_json = MAIN / "exp4_board_sizes.json"
    if main_json.exists():
        with open(main_json, encoding="utf-8") as f:
            mj = json.load(f)
        data[1000] = {k.replace("×", "x"): v for k, v in mj["rave_winrates"].items()}
        print(f"  (dolaczono 1000-sym. z glownej serii: {data[1000]})", flush=True)

    # per-budget difference 7x7 vs 11x11 (H4 expects > 0)
    diffs = {}
    for b, d in data.items():
        if "7x7" in d and "11x11" in d:
            diffs[b] = round(d["7x7"] - d["11x11"], 4)

    with open(OUT / "h4_low_budget.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    with open(OUT / "h4_low_budget.json", "w", encoding="utf-8") as f:
        json.dump({"n_games": n_games,
                   "rave_winrates_by_budget": {str(k): v for k, v in data.items()},
                   "diff_7x7_minus_11x11_by_budget": {str(k): v for k, v in diffs.items()}},
                  f, indent=2, ensure_ascii=False)

    # plot: RAVE winrate vs board size, one line per budget
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    palette = {100: "#60a5fa", 300: "#2563eb", 1000: "#1e3a8a"}
    for b in sorted(data.keys()):
        d = data[b]
        xs = [s for s in sizes if f"{s}x{s}" in d]
        ys = [d[f"{s}x{s}"] * 100 for s in xs]
        ax.plot(xs, ys, marker="o", linewidth=2, markersize=8,
                color=palette.get(b, "#16a34a"), label=f"{b} symulacji/ruch")
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.0f}%", (x, y), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8)
    ax.axhline(50, color="#6b7280", linestyle=":", linewidth=1, label="50% (brak przewagi)")
    ax.axhline(65, color="#ef4444", linestyle="--", linewidth=1.3, label="Prog H1 (65%)")
    ax.set_xticks(list(sizes))
    ax.set_xticklabels([f"{s}x{s}" for s in sizes])
    ax.set_xlabel("Rozmiar planszy", fontsize=11)
    ax.set_ylabel("Win rate UCT-RAVE vs UCT-BASE [%]", fontsize=11)
    ax.set_title("H4: przewaga RAVE vs rozmiar planszy przy roznych budzetach", fontsize=13, fontweight="bold")
    ax.set_ylim(40, 103)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT / "h4_low_budget.png", dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  -> {OUT/'h4_low_budget.png'}", flush=True)
    print(f"  Roznice 7x7 - 11x11 wg budzetu (H4 oczekuje > 0): {diffs}", flush=True)
    return data, diffs


def main():
    t0 = time.time()
    print(f"Wyniki dodatkowe -> {OUT}/", flush=True)
    pw_sweep(n_games=100, iterations=1000, board_size=9)
    h4_low_budget(n_games=100, budgets=(100, 300), sizes=(7, 9, 11))
    print(f"\nGotowe. Czas laczny: {time.time()-t0:.0f}s\nPliki -> {OUT}/", flush=True)


if __name__ == "__main__":
    main()
