import numpy as np
import torch
import torch.nn as nn
from typing import Iterable, Dict, Tuple

from torch import optim
from src.net.neural_network import NeuralNetwork
from src.net.ad import forward_mode_ad
from src.data.config_manager import ConfigManager
import logging
from src.net.state import State
from src.ode.system import ODESystem

logger = logging.getLogger(__name__)


class PINN:
    def __init__(self, ode_system: ODESystem, neural_network: NeuralNetwork):
        self._config = ConfigManager.instance()
        self._neural_network: NeuralNetwork = neural_network
        self._burn_in_epochs: int = self._config.get_burn_in_epochs()
        self._ode_system: ODESystem = ode_system

    def _compute_data_loss(
        self,
        t: torch.Tensor,
        criterion: nn.Module,
        observed_data: torch.Tensor,
        col_vars: Iterable[int],
    ) -> torch.Tensor:
        outputs: torch.Tensor = self._neural_network(t)
        return criterion(
            outputs[:, col_vars], observed_data
        )  # data loss only on measured values "cols"

    def _compute_aux_loss(
        self, criterion: nn.Module, data_aux: torch.Tensor
    ) -> torch.Tensor:
        outputs_aux: torch.Tensor = (
            self._neural_network(torch.zeros(1, device=self._config.get_device()))
            .to(self._config.get_device())
            .squeeze(0)
        )

        # Filter ode outputs
        outputs_aux = outputs_aux[self.neural_network.get_ode_output_indexes()]

        # No more missing data after rescaling
        return criterion(outputs_aux, data_aux)

    def _compute_pinn_loss(self, t: torch.Tensor, criterion: nn.Module) -> torch.Tensor:
        """
        Compute the MSE (criterio) between the neural network's gradient w.r.t. time and
        the right-hand side of the ODE system

        Args:
            t (torch.Tensor): times where to evaluate the system and network
            criterion (nn.Module): loss term criterion

        Returns:
            torch.Tensor: MSE
        """

        self._ode_system.update_parameters(
            self.neural_network.get_estimated_parameters()
        )

        outputs_pinn: torch.Tensor = self._neural_network(t).to(
            self._config.get_device()
        )

        ode_rhs: torch.Tensor = self._ode_system.compute_rhs(t=t, y=outputs_pinn)
        dout_dt: torch.Tensor = forward_mode_ad(self.neural_network, t)[
            :, self.neural_network.get_ode_output_indexes()
        ]

        return criterion(ode_rhs, dout_dt)

    def _compute_bounds_loss(self) -> torch.Tensor:
        """
        Compute the soft constrain for the bounds using symmetric ReLUs

        Returns:
            torch.Tensor: _description_
        """
        estimated_parameters: torch.Tensor = self.neural_network.estimated_parameters
        bounds: Dict[str, Tuple[float, float]] = self._ode_system.get_params_bounds()

        upper = torch.zeros(size=(len(bounds),), device=self._config.get_device())
        lower = torch.zeros(size=(len(bounds),), device=self._config.get_device())

        for i, param_name in enumerate(self.neural_network.parameters_names):
            lower[i], upper[i] = bounds[param_name]

        return (
            torch.nn.ReLU()(estimated_parameters - upper)
            + torch.nn.ReLU()(lower - estimated_parameters)
        ).norm(p=1)

    def _compute_parameters_gradient_loss(self, t: torch.Tensor) -> torch.Tensor:
        """
        Enforce independence on time for parameters when set as output of the neural network
        """

        dparams_dt: torch.Tensor = forward_mode_ad(self._neural_network, t)[
            :, self.neural_network.get_parameter_output_indexes()
        ]
        return 1e-5 * dparams_dt.abs().sum()

    def train(
        self,
        t: torch.Tensor,
        y0: torch.Tensor,
        observed_data: torch.Tensor,
        n_points_pinn: int,
        col_vars: Iterable[int],
        epochs: int,
        loss_weights: Tuple[float, float, float, float, float] = (
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ),
        lr: float = 1e-3,
    ) -> State:
        criterion: nn.Module = nn.MSELoss()
        optimizer: torch.optim.Optimizer = optim.Adam(
            self._neural_network.parameters(), lr=lr
        )

        # Intialize the state object with the associated lists for analysis and debugging
        best_loss: float = float("inf")

        state: State = State()
        state.init_to_list(
            "losses", ["overall", "data", "aux", "pinn", "bounds", "derivative"]
        )
        state.init_to_list("params", list(self.neural_network.parameters_names))
        state.update_attribute(
            "params", "ode", self._ode_system.get_patient_parameters()
        )
        state.update_attribute(
            "model", "dropout", self._neural_network.dropout_probability
        )

        logger.debug(
            "Shapes PINN. Input: %s Initial conditions: %s",
            observed_data.shape,
            y0.shape,
        )
        logger.info(
            "Loss weights: %s. Dropout: %f. Layers: %i. Units: %i",
            loss_weights,
            self.neural_network.dropout_probability,
            self.neural_network.n_hidden_layers,
            self.neural_network.n_hidden_units,
        )

        self._neural_network.train()

        # The time steps on which the pinn loss (and the
        # one constraining the first derivative in case of
        # monte-carlo dropout) will be evaluated
        t_pinn: torch.Tensor = torch.linspace(
            self._config.get_time_start(),
            self._config.get_time_end(),
            n_points_pinn,
            dtype=torch.float32,
            requires_grad=True,
        ).to(self._config.get_device())

        for epoch in range(epochs):
            optimizer.zero_grad()

            # Losses on data and initial conditions (normalized to 1, 0, 1) are computed
            # for all epochs
            loss_data: torch.Tensor = self._compute_data_loss(
                t, criterion, observed_data, col_vars
            )
            loss_aux: torch.Tensor = self._compute_aux_loss(criterion, y0)

            # If condition not taken into account, unstable, loss gets often to nan
            if epoch < self._burn_in_epochs:
                loss: torch.Tensor = loss_data + loss_aux
            else:
                loss_pinn: torch.Tensor = self._compute_pinn_loss(t_pinn, criterion)
                loss_bounds: torch.Tensor = self._compute_bounds_loss()
                loss_derivative: torch.Tensor = torch.zeros(
                    size=(1,), device=self._config.get_device()
                )

                # Enforce the parameters to be constart through time
                if self._config.is_monte_carlo():
                    loss_derivative = (
                        loss_derivative + self._compute_parameters_gradient_loss(t_pinn)
                    )

                if epoch == self._burn_in_epochs:
                    logger.info(
                        "Loss for bounds should start at 0 for ParameterDiscoveryNN: %f",
                        loss_bounds.item(),
                    )

                # Update the training state with the currenly computed losses
                state.update_lists(
                    "losses",
                    {
                        "pinn": loss_pinn.item(),
                        "bounds": loss_bounds.item(),
                        "derivative": loss_derivative.item(),
                    },
                )

                loss: torch.Tensor = (
                    loss_weights[0] * loss_data
                    + loss_weights[1] * loss_aux
                    + loss_weights[2] * loss_pinn
                    + loss_weights[3] * loss_bounds
                    + loss_weights[4] * loss_derivative
                )

                # Update the state if the loss is decreasing
                if loss.item() < best_loss or epoch == self._burn_in_epochs:
                    state.update_attribute("info", "epoch", epoch)
                    state.update_attribute("info", "loss_weights", loss_weights)
                    state.update_attribute(
                        "model", "model_state_dict", self.neural_network.state_dict()
                    )
                    state.update_attribute(
                        "model", "optimizer_state_dict", optimizer.state_dict()
                    )
                    best_loss = loss.item()

            loss.backward()
            optimizer.step()

            # Keep track of loss and estimates values
            state.update_lists(
                "losses",
                {
                    "overall": loss.item(),
                    "data": loss_data.item(),
                    "aux": loss_aux.item(),
                },
            )
            state.update_lists(
                "params",
                {
                    k: v.item()
                    for k, v in self.neural_network.get_estimated_parameters().items()
                },
            )

            if (epoch + 1) % 2_000 == 0 and epoch > self._burn_in_epochs:
                self._log_epochs(epoch, epochs, state, each=2_000)

        # Restore best weights
        if "model_state_dict" in state.get_attributes("model"):
            self.neural_network.load_state_dict(state.get("model", "model_state_dict"))

        self.neural_network.eval()
        if self._config.is_monte_carlo():
            self.neural_network.enable_dropout()

        return state

    def _log_epochs(self, epoch: int, epochs: int, state: State, each: int = 5000):
        pinn_params: Dict[str, float] = {
            k: np.mean(state.get("params", k)[-each:])
            for k in self.neural_network.parameters_names
        }
        true_params: Dict[str, float] = {
            k: self._ode_system.get_patient_parameters()[k] for k in pinn_params
        }

        params_info: str = f"ODE params:{true_params}\tPINN params:\t{pinn_params}"

        logger.info(
            "Epoch [%d/%d], Loss: %4f [data: %f, aux: %f, pinn: %f, bounds: %f, derivative: %f]",
            epoch + 1,
            epochs,
            np.mean(state.get("losses", "overall")[-each:]),
            np.mean(state.get("losses", "data")[-each:]),
            np.mean(state.get("losses", "aux")[-each:]),
            np.mean(state.get("losses", "pinn")[-each:]),
            np.mean(state.get("losses", "bounds")[-each:]),
            np.mean(state.get("losses", "derivative")[-each:]),
        )
        logger.info(params_info)

    @property
    def neural_network(self) -> NeuralNetwork:
        return self._neural_network
