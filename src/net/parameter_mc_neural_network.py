from typing import Dict, List, Tuple
import torch
from typing_extensions import override

from src.net.neural_network import NeuralNetwork
import logging

logger: logging.Logger = logging.getLogger(__name__)


class ParameterMCNeuralNetwork(NeuralNetwork):
    """
    Network that estimates the parameters of the ODE
    as its outputs, allowing to use dropout as
    uncertainy quantification tool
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
            output_size=output_size + len(parameters_to_estimate),
            activation=activation,
            dropout_probability=dropout_probability,
            parameters_to_estimate=parameters_to_estimate,
            output_variables=output_variables,
        )

        self._extended_output_variables = (
            list(self._output_variables) + self._parameters_names
        )

    @override
    def get_estimated_parameters(self) -> Dict[str, torch.Tensor]:
        # Parameters' mean
        parameters: torch.Tensor = self.estimated_parameters

        return {
            self._parameters_names[i]: parameters[i]
            for i in range(len(self._parameters_names))
        }

    @override
    def get_ode_output_indexes(self) -> List[int]:
        return list(range(len(self._output_variables)))

    @override
    def get_parameter_output_indexes(self) -> List[int]:
        return list(range(len(self._output_variables), self._output_size))

    def predict(self, t: torch.Tensor, n: int = 1000) -> Dict[str, torch.Tensor]:
        self._check_dropout_layers(mc=True)

        y_hats: Dict[str, torch.Tensor] = {
            var: torch.zeros(len(t), n) for var in self._extended_output_variables
        }

        i: int
        for i in range(n):
            y_hat: torch.Tensor = self(t)

            j: int
            var: str
            for j, var in enumerate(self._extended_output_variables):
                y_hats[var][:, i] = y_hat[:, j]

        return y_hats

    def compute_statistics(
        self, y_hats: Dict[str, torch.Tensor]
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Computes mean and standard deviation for the given input.
        the standard deviation is computed as the std of the stds of each prediction.

        Args:
            y_hats (Dict[str, torch.Tensor]): predictions mapping obtained with the predict() method

        Returns:
            statistics(Dict[str, Tuple[torch.Tensor, torch.Tensor]]): mapping {key: (mean, std), ...}
        """
        statistics = {}  # {key: (mean, std)}

        for parameter in y_hats:
            statistics[parameter] = (y_hats[parameter].mean(), y_hats[parameter].std())

        return statistics

    @property
    def estimated_parameters(self) -> torch.Tensor:
        """
        Computes the estimated parameters as the mean over time
        evaluating one data point per minute.

        Returns:
            torch.Tensor: the parameters' estimated values in the order defined by
                the parameters_names attribute
        """
        # mean
        t = torch.linspace(
            self._config.get_time_start(),
            self._config.get_time_end(),
            180,
            device=self._config.get_device(),
        )
        return self(t)[:, -len(self._parameters_names) :].mean(dim=(0,))
