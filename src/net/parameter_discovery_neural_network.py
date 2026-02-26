from typing import Dict, List, Optional
import torch
from typing_extensions import override

from src.net.neural_network import NeuralNetwork
import logging

logger: logging.Logger = logging.getLogger(__name__)


class ParameterDiscoveryNeuralNetwork(NeuralNetwork):
    """
    Network estimating the parameters of the system of ODE as
    weights
    """

    def __init__(
        self,
        input_size: int,
        n_hidden_layers: int,
        n_hidden_units: int,
        output_size: int,
        parameters_to_estimate: Dict[str, torch.Tensor],
        activation: torch.nn.Module,
        dropout_probability: float,
        output_variables: List[str],
    ):
        NeuralNetwork.__init__(
            self,
            input_size=input_size,
            n_hidden_layers=n_hidden_layers,
            n_hidden_units=n_hidden_units,
            output_size=output_size,
            activation=activation,
            dropout_probability=dropout_probability,
            parameters_to_estimate=parameters_to_estimate,
            output_variables=output_variables,
        )

        self._estimated_parameters = torch.nn.Parameter(
            torch.tensor(
                list(parameters_to_estimate.values()), device=self._config.get_device()
            )
        )
        logger.info(
            "Setting up ParameterDiscoveryNetwork for parameters: %s. Inital parameters: %s",
            list(parameters_to_estimate.keys()),
            self._estimated_parameters.data,
        )

    @override
    def get_estimated_parameters(self) -> Dict[str, torch.Tensor]:
        parameters: torch.Tensor = self.estimated_parameters
        return {name: parameters[i] for i, name in enumerate(self._parameters_names)}

    @property
    def estimated_parameters(self) -> torch.nn.Parameter:
        return self._estimated_parameters

    @override
    def get_ode_output_indexes(self) -> List[int]:
        return list(range(self._output_size))

    @override
    def predict(self, t: torch.Tensor) -> Dict[str, torch.Tensor]:
        self._check_dropout_layers(mc=False)

        y_hats: Dict[str, torch.Tensor] = {}
        y_hat: torch.Tensor = self(t)

        i: int
        var: str
        for i, var in enumerate(self._output_variables):
            y_hats[var] = y_hat[:, i]

        return y_hats
