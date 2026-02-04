"""Script for running and plotting the FDM solution."""

from viz import create_animation, plot_snapshots
import numpy as np
from project import (
    load_config,
    solve_heat_equation,
)


def main():
    cfg = load_config("config.yaml")

    print("Solving heat equation with FDM...")
    #x, y, t, T_fdm = solve_heat_equation(cfg)

    from dataclasses import replace
    from dataclasses import fields, asdict
    from matplotlib import pyplot as plt

    cfg_isolert = replace(cfg, h=10)
    #cfg_darlig_isolert = replace(cfg,h=10000.0,)


    a,b,c, Medisolasjon = solve_heat_equation(cfg_isolert)

    strength_values = np.linspace(20.0, 130.0, 20)  # f.eks. 0 → 30
    final_temperatures = []

    for s in strength_values:
        cfg_dårlig_isolert = replace(cfg, source_strength=s)
        _, _, _, T = solve_heat_equation(cfg_dårlig_isolert)

        # Gjennomsnittstemperatur ved siste tidspunkt
        T_final_mean = T[-1].mean()
        final_temperatures.append(T_final_mean)

    final_temperatures = np.array(final_temperatures)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    # Data
    ax.plot(
        strength_values,
        final_temperatures,
        marker="o",
        linewidth=2,
        label="Simulert sluttverdi: gj.snittstemperatur"
    )

    # Enkel lineær trendlinje (nyttig siden modellen ofte er lineær)
    m, b = np.polyfit(strength_values, final_temperatures, 1)
    ax.plot(
        strength_values,
        m * strength_values + b,
        linestyle="--",
        linewidth=1.5,
        label=fr"Lineær tilpasning: $\bar T \approx {m:.3g}\,S + {b:.3g}$"
    )

    # Akser, tittel, forklaringer
    ax.set_title("Sluttemperatur som funksjon av varmekildestyrke")
    ax.set_xlabel("Varmekildestyrke (source_strength) [K/h]")
    ax.set_ylabel(r"Gjennomsnittstemperatur ved slutt $\bar{T}(t_{\mathrm{end}})$ [$^\circ$C]")

    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="best")
    fig.tight_layout()
    plt.show()

    # plt.plot(T_diff_total_val[0],T_diff_total_val[1])
    # plt.show()

    # print("\nGenerating FDM visualizations...")
    # plot_snapshots(
    #     x,
    #     y,
    #     t,
    #     T_diff,
    #     save_path="output/diff/diff_snapshots.png",
    # )
    # create_animation(
    #     x, y, t, T_diff, title="FDM_diff", save_path="output/diff/diff_animation.gif"
    # )


if __name__ == "__main__":
    main()
