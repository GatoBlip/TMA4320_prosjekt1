"""Loss functions for PINN training."""

import jax.numpy as jnp
from jax import grad, vmap

from .config import Config
from .model import forward


def data_loss(
    nn_params: list[tuple[jnp.ndarray, jnp.ndarray]], sensor_data, cfg: Config
) -> jnp.ndarray:
    """MSE loss between predictions and sensor measurements.

    Args:
        nn_params: Network parameters (list of (w, b) tuples)
        sensor_data: Array of [x, y, t, T_measured] (N, 4)
        cfg: Configuration

    Returns:
        Mean squared error
    """
    x, y, t, T_true = (
        sensor_data[:, 0],
        sensor_data[:, 1],
        sensor_data[:, 2],
        sensor_data[:, 3],
    )

    #######################################################################
    # Oppgave 4.2: Start
    #######################################################################

    #lar NN predikere hva temperaturen blir i alle romtidpunkt hvor vi har en sensor
    #forward tar inn en array med punkt i romtiden (et bestemt (xi,yi,ti)) og spytter ut predikert temperatur i det punktet
    T_pred = forward(nn_params, x, y, t, cfg)

    #siden vi ga x,y og t (arrayer) til forward spytter den ut predikert temperatur i rekkefølgen som den går gjennom
    #hver xi, yi og ti. Altså x, y og t er alle arrayer som når du matcher dem opp får du en array med shape (N,3)
    #hver rad i det arrayet gir en predikert temperatur for akkurat det punket (xi,yi,ti) Dette blir en array med form
    # (N,) som da er predikert temperatur i rekkefølgen du går gjennom punktene. T_true har samme form som dette fordi
    #de ble matchet opp tidligere i koden (utenfor ####)
    #dette gjør at T_pred har shape (N,) og T_true har shape (N,) og de matcher henholdsvis samme punkt
    data_loss_val = jnp.mean((T_pred - T_true) ** 2)

    #######################################################################
    # Oppgave 4.2: Slutt (se også ic_loss)
    #######################################################################

    return data_loss_val


def ic_loss(
    nn_params: list[tuple[jnp.ndarray, jnp.ndarray]],
    ic_points: jnp.ndarray,
    cfg: Config,
) -> jnp.ndarray:
    """Initial condition loss: T(x, y, 0) = T_outside.

    Args:
        nn_params: Network parameters (list of (w, b) tuples)
        ic_points: Array of [x, y, 0] points (N, 3)
        cfg: Configuration

    Returns:
        Mean squared IC error
    """
    x, y = ic_points[:, 0], ic_points[:, 1]

    #######################################################################
    # Oppgave 4.2: Start
    #######################################################################

    #Vi lager en array som har samme størrelse som antall sensorpunkt ved initial condition
    T_init = jnp.full((ic_points.shape[0],), cfg.T_outside) #samme som cfg.T_outside * jnp.ones(len(ic_points))

    #Her gjør vi egentlig akkurat det samme som i data_loss. Vi lar forward lage sin prediksjon av temperaturen ved t=0,
    #så trekker vi fra T_init. Begge vil ha samme form (N,) altså en array med kun tall. Posisjon er ikke viktig her,
    #siden T_init har samme verdi overalt i arrayet.
    T_pred = forward(nn_params, x, y, jnp.zeros_like(x), cfg)
    ic_loss_val = jnp.mean((T_pred - T_init)**2)

    #######################################################################
    # Oppgave 4.2: Slutt (se også data_loss)
    #######################################################################

    return ic_loss_val


def physics_loss(pinn_params, interior_points, cfg: Config):
    """PDE residual loss at collocation points.

    Args:
        pinn_params: Full pinn_params dict with 'nn', 'log_alpha', 'log_power'
        interior_points: Array of [x, y, t] points (N, 3)
        cfg: Configuration

    Returns:
        Mean squared PDE residual
    """
    x, y, t = interior_points[:, 0], interior_points[:, 1], interior_points[:, 2]

    #######################################################################
    # Oppgave 5.2: Start
    #######################################################################

    #så egentlig på bc_loss og implementerte ca samme form på ting
    def _pde_residual_scalar(pinn_params, x, y, t, cfg: Config):
        def T_fn(x, y, t):
            return forward(pinn_params["nn"], x, y, t, cfg)

        # Compute spatial gradients using automatic differentiation
        T_t = grad(T_fn, 2)(x, y, t) 
        T_xx = grad(grad(T_fn, 0), 0)(x, y, t)
        T_yy = grad(grad(T_fn, 1), 1)(x, y, t)


        alpha = jnp.exp(pinn_params["log_alpha"])
        power = jnp.exp(pinn_params["log_power"])

        residual = T_t -alpha*(T_xx + T_yy) -power*cfg.is_source(x, y)
        return residual

    residuals = vmap(lambda xi, yi, ti: _pde_residual_scalar(pinn_params, xi, yi, ti, cfg))(x, y, t)

    physics_loss_val = jnp.mean(residuals**2)

    #######################################################################
    # Oppgave 5.2: Slutt
    #######################################################################

    return physics_loss_val


def bc_loss(pinn_params: dict, bc_points, cfg: Config) -> jnp.ndarray:
    """Robin boundary condition loss: -k * grad(T) . n = h * (T - T_out).

    Args:
        pinn_params: Full pinn_params dict with 'nn', 'log_k', 'log_h' keys
        bc_points: Array of [x, y, t, nx, ny] points (N, 5) where (nx, ny) is outward normal
        cfg: Configuration with k, h, T_outside

    Returns:
        Mean squared BC residual
    """
    x, y, t = bc_points[:, 0], bc_points[:, 1], bc_points[:, 2]
    nx, ny = bc_points[:, 3], bc_points[:, 4]

    def _bc_residual_scalar(pinn_params, x, y, t, nx, ny, cfg: Config):
        """Compute Robin BC residual: -k * grad(T) . n - h * (T - T_out) = 0.

        Args:
            pinn_params: Full pinn_params dict with 'nn', 'log_k', 'log_h' keys
            x, y, t: Point on boundary (scalars)
            nx, ny: Outward normal components (scalars)
            cfg: Configuration

        Returns:
            BC residual (scalar)
        """

        def T_fn(x, y, t):
            return forward(pinn_params["nn"], x, y, t, cfg)

        # Compute spatial gradients using automatic differentiation
        T_x = grad(T_fn, 0)(x, y, t)
        T_y = grad(T_fn, 1)(x, y, t)

        # Temperature at boundary point
        T = T_fn(x, y, t)

        # Robin BC: -k * (grad T . n) = h * (T - T_out)
        grad_T_dot_n = T_x * nx + T_y * ny
        k = jnp.exp(pinn_params["log_k"])
        h = jnp.exp(pinn_params["log_h"])
        residual = -k * grad_T_dot_n - h * (T - cfg.T_outside)

        return residual

    residuals = vmap(
        lambda xi, yi, ti, nxi, nyi: _bc_residual_scalar(
            pinn_params, xi, yi, ti, nxi, nyi, cfg
        )
    )(x, y, t, nx, ny)

    bc_loss_val = jnp.mean(residuals**2)

    return bc_loss_val
