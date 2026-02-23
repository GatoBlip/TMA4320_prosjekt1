"""Training routines for NN and PINN models."""

import jax
import jax.numpy as jnp
from jax import jit
from tqdm import tqdm

from .config import Config
from .loss import bc_loss, data_loss, ic_loss, physics_loss
from .model import init_nn_params, init_pinn_params
from .optim import adam_step, init_adam
from .sampling import sample_bc, sample_ic, sample_interior


def train_nn(
    sensor_data: jnp.ndarray, cfg: Config
) -> tuple[list[tuple[jnp.ndarray, jnp.ndarray]], dict]:
    """Train a standard neural network on sensor data only.

    Args:
        sensor_data: Sensor measurements [x, y, t, T]
        cfg: Configuration

    Returns:
        params: Trained network parameters
        losses: Dictionary of loss histories
    """
    key = jax.random.key(cfg.seed)
    nn_params = init_nn_params(cfg)
    adam_state = init_adam(nn_params)

    losses = {"total": [], "data": [], "ic": []}  # Fill with loss histories

    #######################################################################
    # Oppgave 4.3: Start
    #######################################################################

    def train_step(nn_params, adam_state, ic_epoch):
        def objective_fn(params):
            data_val = data_loss(params, sensor_data, cfg)
            ic_val   = ic_loss(params, ic_epoch, cfg)
            total    = cfg.lambda_data * data_val + cfg.lambda_ic * ic_val
            return total, (data_val, ic_val)

        #Jax bruker her automatisk derivasjon
        (value, (data_val, ic_val)), grads = jax.value_and_grad(objective_fn, has_aux=True)(nn_params)

        nn_params, adam_state = adam_step(nn_params, grads, adam_state, lr=cfg.learning_rate)


        return nn_params, adam_state, value, data_val, ic_val


    train_step_jit = jax.jit(train_step)


    for _ in tqdm(range(cfg.num_epochs), desc="Training NN"):
        ic_epoch, key = sample_ic(key, cfg)

        nn_params, adam_state, value, data_val, ic_val = train_step_jit(nn_params, adam_state, ic_epoch)

        losses["total"].append(float(value))
        losses["data"].append(float(data_val))
        losses["ic"].append(float(ic_val))


    #######################################################################
    # Oppgave 4.3: Slutt
    #######################################################################

    return nn_params, {k: jnp.array(v) for k, v in losses.items()}


EPS_NORM = 1e-12

def tree_l2_norm(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    return jnp.sqrt(sum([jnp.sum(x**2) for x in leaves]) + EPS_NORM)

def train_pinn(sensor_data: jnp.ndarray, cfg: Config) -> tuple[dict, dict]:
    """Train a physics-informed neural network.

    Args:
        sensor_data: Sensor measurements [x, y, t, T]
        cfg: Configuration

    Returns:
        pinn_params: Trained parameters (nn weights + alpha)
        losses: Dictionary of loss histories
    """
    key = jax.random.key(cfg.seed)
    pinn_params = init_pinn_params(cfg)
    opt_state = init_adam(pinn_params)

    losses = {"total": [], "data": [], "physics": [], "ic": [], "bc": []}

    #######################################################################
    # Oppgave 5.3: Start
    #######################################################################

    # Adaptive lambdas 
    lambdas = {
        "data": jnp.array(1.0), 
        "ic":   jnp.array(float(cfg.lambda_ic)),
        "bc":   jnp.array(float(cfg.lambda_bc)),
        "ph":   jnp.array(float(cfg.lambda_physics)),
    }

    beta = 0.95  
    eps  = 1e-8
    lam_min, lam_max = 1e-3, 1e3

    def train_step(pinn_params, opt_state, lambdas, interior_epoch, ic_epoch, bc_epoch):
        #Del-lossene
        def loss_terms(p):
            data_val = data_loss(p["nn"], sensor_data, cfg)
            ic_val   = ic_loss(p["nn"], ic_epoch, cfg)
            bc_val   = bc_loss(p, bc_epoch, cfg)
            ph_val   = physics_loss(p, interior_epoch, cfg)
            return data_val, ic_val, bc_val, ph_val

        #Loss som funksjon av nn-parametere (for gradnorm)
        nn_fixed = pinn_params["nn"]

        def data_only(nn_params):
            return data_loss(nn_params, sensor_data, cfg)

        def ic_only(nn_params):
            return ic_loss(nn_params, ic_epoch, cfg)

        def bc_only(nn_params):
            p = dict(pinn_params)
            p["nn"] = nn_params
            return bc_loss(p, bc_epoch, cfg)

        def ph_only(nn_params):
            p = dict(pinn_params)
            p["nn"] = nn_params
            return physics_loss(p, interior_epoch, cfg)

        #Gradientnormer mht. NN-parametere
        g_data = tree_l2_norm(jax.grad(data_only)(nn_fixed))
        g_ic   = tree_l2_norm(jax.grad(ic_only)(nn_fixed))
        g_bc   = tree_l2_norm(jax.grad(bc_only)(nn_fixed))
        g_ph   = tree_l2_norm(jax.grad(ph_only)(nn_fixed))

        #Data-ankret skalering
        lam_data_new = jnp.array(1.0)
        lam_ic_new   = g_data / (g_ic + eps)
        lam_bc_new   = g_data / (g_bc + eps)
        lam_ph_new   = g_data / (g_ph + eps)

        #Clamp for stabilitet
        lam_ic_new = jnp.clip(lam_ic_new, lam_min, lam_max)
        lam_bc_new = jnp.clip(lam_bc_new, lam_min, lam_max)
        lam_ph_new = jnp.clip(lam_ph_new, lam_min, lam_max)

        # EMA-glatting
        lam_ic = beta * lambdas["ic"] + (1.0 - beta) * lam_ic_new
        lam_bc = beta * lambdas["bc"] + (1.0 - beta) * lam_bc_new
        lam_ph = beta * lambdas["ph"] + (1.0 - beta) * lam_ph_new

        new_lambdas = {
            "data": lam_data_new,
            "ic":   lam_ic,
            "bc":   lam_bc,
            "ph":   lam_ph,
        }

        #stopp gradient gjennom lambdas
        lam = jax.lax.stop_gradient(new_lambdas)

        #Total objective
        def objective_fn(p):
            data_val, ic_val, bc_val, ph_val = loss_terms(p)
            total = (
                lam["data"] * data_val
                + lam["ic"] * ic_val
                + lam["bc"] * bc_val
                + lam["ph"] * ph_val
            )
            return total, (data_val, ic_val, bc_val, ph_val)

        (value, (data_val, ic_val, bc_val, ph_val)), grads = jax.value_and_grad(
            objective_fn, has_aux=True
        )(pinn_params)

        pinn_params, opt_state = adam_step(pinn_params, grads, opt_state, lr=cfg.learning_rate)

        return pinn_params, opt_state, new_lambdas, value, data_val, ic_val, bc_val, ph_val

    train_step_jit = jax.jit(train_step)

    for _ in tqdm(range(cfg.num_epochs), desc="Training PINN"):
        interior_epoch, key = sample_interior(key, cfg)
        ic_epoch, key = sample_ic(key, cfg)
        bc_epoch, key = sample_bc(key, cfg)

        pinn_params, opt_state, lambdas, value, data_val, ic_val, bc_val, ph_val = train_step_jit(
            pinn_params, opt_state, lambdas, interior_epoch, ic_epoch, bc_epoch
        )

        losses["total"].append(float(value))
        losses["data"].append(float(data_val))
        losses["ic"].append(float(ic_val))
        losses["bc"].append(float(bc_val))
        losses["physics"].append(float(ph_val))

    #######################################################################
    # Oppgave 5.3: Slutt
    #######################################################################

    return pinn_params, {k: jnp.array(v) for k, v in losses.items()}
