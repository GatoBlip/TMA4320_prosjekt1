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
    x, y, t, T_fdm = solve_heat_equation(cfg)

    from dataclasses import replace

    cfg_isolert = replace(cfg, h=0)
    cfg_darlig_isolert = replace(cfg, h=10000.0)

    a,b,c, Medisolasjon = solve_heat_equation(cfg_isolert)
    d,e,f, Utenisolasjon = solve_heat_equation(cfg_darlig_isolert)

    k = 24  # tidspunkt (24 h)

    T_diff = Medisolasjon - Utenisolasjon
    print(T_diff[24])

    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 4))
    im = plt.imshow(
        T_diff,
        origin="lower",
        extent=[float(x.min()), float(x.max()), float(y.min()), float(y.max())],
        aspect="auto",
        cmap="hot",          # <-- samme type farge som FDM-plottet
    )
    plt.colorbar(im, label="ΔT (isolert − uisolert)")
    plt.title(f"ΔT etter {k} h")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.tight_layout()
    plt.show()


    print("\nGenerating FDM visualizations...")
    plot_snapshots(
        x,
        y,
        t,
        T_fdm,
        save_path="output/fdm/fdm_snapshots.png",
    )
    create_animation(
        x, y, t, T_fdm, title="FDM", save_path="output/fdm/fdm_animation.gif"
    )


if __name__ == "__main__":
    main()
