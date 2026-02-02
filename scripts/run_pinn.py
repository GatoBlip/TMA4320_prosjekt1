"""Script for training and plotting the PINN model."""

import os

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from viz import create_animation, plot_snapshots

from project import (
    generate_training_data,
    load_config,
    predict_grid,
    train_pinn,
)


def main():
    cfg = load_config("config.yaml")

    #######################################################################
    # Oppgave 5.4: Start
    #######################################################################

    x, y, t, T_fdm, sensor_data = generate_training_data(cfg)
    params, losses = train_pinn(sensor_data, cfg)

    T_pred = predict_grid(params["nn"],x,y,t,cfg)

    plot_snapshots(
        x,
        y,
        t,
        T_pred,
        save_path="output/pinn/pinn_snapshots.png",
    )
    create_animation(
        x, y, t, T_pred, title="PINN prediction", save_path="output/pinn/pinn_animation.gif"
    )

    plt.figure("PINN loss")
    plt.plot(losses["total"], label="Total loss")
    plt.plot(losses["data"], label="Data loss")
    plt.plot(losses["ic"], label="IC loss")
    plt.plot(losses["bc"], label="BC loss")
    plt.plot(losses["physics"], label="PDE loss")

    plt.xlabel("Epoker")
    plt.ylabel("Loss")
    plt.title("Training losses")
    plt.legend()
    plt.grid(True)
    plt.show()

    #######################################################################
    # Oppgave 5.4: Slutt
    #######################################################################


if __name__ == "__main__":
    main()
