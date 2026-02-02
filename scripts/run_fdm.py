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

    cfg_isolert = replace(cfg, h=10)
    cfg_darlig_isolert = replace(cfg, h=10000.0)

    a,b,c, Medisolasjon = solve_heat_equation(cfg_isolert)
    d,e,f, Utenisolasjon = solve_heat_equation(cfg_darlig_isolert)

    k = 24  # tidspunkt (24 h)

    T_diff = Medisolasjon - Utenisolasjon

    T_diff_total_val = T_diff.sum(axis=(1, 2), keepdims=True).squeeze()
    Utenisolasjon_total_val = Utenisolasjon.sum(axis=(1, 2), keepdims=True).squeeze()

    from matplotlib import pyplot as plt

    #plt.plot(c, T_diff_total_val)
    plt.plot(c, Utenisolasjon_total_val)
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
