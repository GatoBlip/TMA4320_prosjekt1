"""Script for training and plotting the NN model."""

import os

import matplotlib.pyplot as plt
import numpy as np
from viz import create_animation, plot_snapshots

from project import (
    generate_training_data,
    load_config,
    predict_grid,
    train_nn,
)


def main():
    cfg = load_config("config.yaml")

    #######################################################################
    # Oppgave 4.4: Start
    #######################################################################
    
    x, y, t, T_fdm, sensor_data = generate_training_data(cfg)
    params, losses = train_nn( sensor_data, cfg)

    T_pred = predict_grid(params,x,y,t,cfg)

    plot_snapshots(
        x,
        y,
        t,
        T_pred,
        save_path="output/nn/nn_snapshots.png",
    )
    create_animation(
        x, y, t, T_pred, title="NN prediction", save_path="output/nn/nn_animation.gif"
    )

    plt.figure("NN loss")
    plt.plot(losses["total"], label="Total loss")
    plt.plot(losses["data"], label="Data loss")
    plt.plot(losses["ic"], label="IC loss")

    plt.xlabel("Epoker")
    plt.ylabel("Loss")
    plt.title("Training losses")
    plt.legend()
    plt.grid(True)
    plt.show()


    #######################################################################
    # Oppgave 4.4: Slutt
    #######################################################################


if __name__ == "__main__":
    main()
