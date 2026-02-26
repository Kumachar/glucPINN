import torch
import torch.nn as nn
from typing import Dict, List
import logging
from abc import ABC, abstractmethod
from src.data.config_manager import ConfigManager

logger = logging.getLogger(__name__)


class NeuralNetwork(nn.Module, ABC):
    """
    Neural network abstract class to then define both a network for estimating the ODE
    parameters as weights and the monte-carlo uq estimation network.
    """

    def __init__(
        self,
        input_size: int,
        n_hidden_layers: int,
        n_hidden_units: int,
        output_size: int,
        activation: torch.nn.Module,
        output_variables: List[str],
        parameters_to_estimate: Dict[str, torch.Tensor],
        dropout_probability: float = 0.0,
    ):
        nn.Module.__init__(self)
        self._config = ConfigManager.instance()

        self._input_size: int = input_size
        self._n_hidden_layers: int = n_hidden_layers
        self._n_hidden_units: int = n_hidden_units
        self._output_size: int = output_size
        self._dropout_probability: float = dropout_probability
        self._output_variables: List[str] = output_variables
        self._parameters_names: List[str] = list(parameters_to_estimate.keys())

        self._layers: torch.nn.Sequential = nn.Sequential(
            *self._initialize_layers(activation)
        )
        self._out: torch.nn.Linear = nn.Linear(self._n_hidden_units, self._output_size)
        self.to(self._config.get_device())

        logger.info("Running with %s", self.__class__.__name__)

    def _initialize_layers(self, activation: nn.Module) -> List[torch.nn.Module]:
        """
        Initializes the layers of the neural network besides the
        output layer, optionally adding dropout to each hidden layer

        Args:
            activation (nn.Module): the activation function used

        Returns:
            List[torch.nn.Module]: list of layers
        """

        layers_list: List[torch.nn.Module] = [
            nn.Linear(self._input_size, self._n_hidden_units),
            activation,
        ]

        for _ in range(self._n_hidden_layers - 1):
            layers_block: List[torch.nn.Module] = [
                nn.Linear(self._n_hidden_units, self._n_hidden_units),
                activation,
            ]

            if self._dropout_probability != 0:
                layers_block.append(nn.Dropout(self._dropout_probability))
            layers_list.extend(layers_block)

        return layers_list

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        """
        Forward pass computations of the network
        """
        x: torch.Tensor = input_.unsqueeze(1)
        h: torch.Tensor = self._layers(x)
        return self._out(h)

    @abstractmethod
    def get_estimated_parameters(self) -> Dict[str, torch.Tensor]:
        """
        Mapping from the parameters' names to their estimated values
        """
        raise NotImplementedError

    def enable_dropout(self) -> None:
        """
        Activates dropout to enable uncertainty estimation during inference
        """

        for layer in self.modules():
            # Layer name stars with Dropout_
            if layer.__class__.__name__.startswith("Dropout"):
                layer.train()

    def _check_dropout_layers(self, mc: bool = False) -> None:
        """
        Ensures whether the dropout layers are still activated for
        inference
        """
        for layer in self.modules():
            if layer.__class__.__name__.startswith("Dropout"):
                if mc and not layer.training:
                    raise RuntimeError(f"Dropout layer [{layer}] is in eval mode.")
                elif not mc and layer.training:
                    raise RuntimeError(f"Dropout layer [{layer}] is in train mode.")

    @abstractmethod
    def predict(self, t: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Return a mapping between variable to be estimated and the neural network prediction

        Args:
            t (torch.Tensor): times where to evaluate the model

        Returns:
            Dict[str, torch.Tensor]:
        """
        raise NotImplementedError

    def get_ode_output_indexes(self) -> List[int]:
        """
        Returns the network indexes associated with
        the value of the ODE variables (e.g. {G, X, I} for the Bergman's model)
        """
        return list(range(self._output_size))

    def get_parameter_output_indexes(self) -> List[int]:
        """
        Returns the network indexes associated with
        the value of the ODE parameters (e.g. {alpha_1, alpha_2,...} for the Bergman's model).
        This is available only in case the parameters are not considered as
        weights of the model.
        """
        raise RuntimeError(
            f"Parameters are not set as outputs for {self.__class__.__name__}"
        )

    @property
    def dropout_probability(self):
        return self._dropout_probability

    @property
    def n_hidden_layers(self):
        return self._n_hidden_layers

    @property
    def n_hidden_units(self):
        return self._n_hidden_units

    @property
    def parameters_names(self):
        return self._parameters_names
