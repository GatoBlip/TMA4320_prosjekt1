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

    #Metode 1, skjønner hva som skjer her
    
    # from tqdm import tqdm
    # for _ in tqdm(range(cfg.num_epochs), desc="Training NN"):
    #     ic_epoch, key = sample_ic(key, cfg)

    #     #må definere objektivfunksjonen fordi JAX forventer en funksjon for å gjøre AD (automatisk derivasjon)
    #     def objective_fn(nn_params):
    #         return cfg.lambda_data*data_loss(nn_params, sensor_data, cfg) + cfg.lambda_ic*ic_loss(nn_params, ic_epoch, cfg)
    #     value, grads = jax.value_and_grad(objective_fn)(nn_params)


    #     # adam_state: vekter som oppdateres for hvert steg
    #     # grads: gradienten av loss_fn med respekt til nn_params
    #     nn_params, adam_state = adam_step(nn_params, grads, adam_state, lr=cfg.learning_rate)


    #     #Lagrer dataen slik i en dictionary losses
    #     data_val = data_loss(nn_params, sensor_data, cfg)
    #     ic_val = ic_loss(nn_params, ic_epoch, cfg)

    #     losses["total"].append(float(value))
    #     losses["data"].append(float(data_val))
    #     losses["ic"].append(float(ic_val))



    #Metode 2

    #JIT metode, chatgpt sin løsning, mye raskere, men skjønner ikke hvorfor
    def train_step(nn_params, adam_state, ic_epoch):
        def objective_fn(params):
            data_val = data_loss(params, sensor_data, cfg)
            ic_val   = ic_loss(params, ic_epoch, cfg)
            total    = cfg.lambda_data * data_val + cfg.lambda_ic * ic_val
            return total, (data_val, ic_val)

        #Jax bruker her automatisk derivasjon
        (value, (data_val, ic_val)), grads = jax.value_and_grad(objective_fn, has_aux=True)(nn_params)

        #adams algoritme, hva enn nå det er
        nn_params, adam_state = adam_step(nn_params, grads, adam_state, lr=cfg.learning_rate)


        return nn_params, adam_state, value, data_val, ic_val


    train_step_jit = jax.jit(train_step)


    for _ in tqdm(range(cfg.num_epochs), desc="Training NN"):
        # Sample IC points OUTSIDE jit (QMC uses Python int/seed)
        ic_epoch, key = sample_ic(key, cfg)

        nn_params, adam_state, value, data_val, ic_val = train_step_jit(nn_params, adam_state, ic_epoch)

        losses["total"].append(float(value))
        losses["data"].append(float(data_val))
        losses["ic"].append(float(ic_val))


    #######################################################################
    # Oppgave 4.3: Slutt
    #######################################################################

    return nn_params, {k: jnp.array(v) for k, v in losses.items()}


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

    def train_step(pinn_params, opt_state, ic_epoch, bc_epoch):
        def objective_fn(pinn_params):
            data_val = data_loss(pinn_params["nn"], sensor_data, cfg)
            ic_val   = ic_loss(pinn_params["nn"], ic_epoch, cfg)
            bc_val = bc_loss(pinn_params, bc_epoch, cfg)
            pde_val = physics_loss(pinn_params, interior_epoch, cfg)
            total    = cfg.lambda_data * data_val + cfg.lambda_ic * ic_val + cfg.lambda_physics*pde_val + cfg.lambda_bc*bc_val
            return total, (data_val, ic_val, bc_val, pde_val)

        #Jax bruker her automatisk derivasjon
        (value, (data_val, ic_val, bc_val, pde_val)), grads = jax.value_and_grad(objective_fn, has_aux=True)(pinn_params)

        #adams algoritme, hva enn nå det er
        pinn_params, opt_state = adam_step(pinn_params, grads, opt_state, lr=cfg.learning_rate)


        return pinn_params, opt_state, value, data_val, ic_val, bc_val, pde_val


    train_step_jit = jax.jit(train_step)

    for _ in tqdm(range(cfg.num_epochs), desc="Training PINN"):
        # Sample IC points OUTSIDE jit (QMC uses Python int/seed)
        interior_epoch, key = sample_interior(key, cfg)
        ic_epoch, key = sample_ic(key, cfg)
        bc_epoch, key = sample_bc(key, cfg)

        pinn_params, opt_state, value, data_val, ic_val, bc_val, pde_val = train_step_jit(pinn_params, opt_state, ic_epoch, bc_epoch)

        losses["total"].append(float(value))
        losses["data"].append(float(data_val))
        losses["ic"].append(float(ic_val))
        losses["bc"].append(float(bc_val))
        losses["physics"].append(float(pde_val))

    #######################################################################
    # Oppgave 5.3: Slutt
    #######################################################################

    return pinn_params, {k: jnp.array(v) for k, v in losses.items()}
