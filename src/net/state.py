from pathlib import Path
from typing import Any, List, Optional
import pickle
from typing import Type, Tuple, Any
from src.net.neural_network import NeuralNetwork
from src.net.parameter_mc_neural_network import ParameterMCNeuralNetwork
from src.net.parameter_discovery_neural_network import ParameterDiscoveryNeuralNetwork
from src.data.config_manager import ConfigManager
from src.ode.system import ODESystem
import logging
import torch
from torch import nn


logger = logging.getLogger(__name__)


def get_neural_network_class() -> Type[NeuralNetwork]:
    """
    Obtain the neural network class based on the configuration file
    """
    return (
        ParameterMCNeuralNetwork
        if ConfigManager.instance().is_monte_carlo()
        else ParameterDiscoveryNeuralNetwork
    )


def activation_function_map(activation: str):
    """
    Maps each of the activations names to torch modules.
    """
    match activation.lower():
        case "relu":
            return nn.ReLU()
        case "leaky_relu":
            return nn.LeakyReLU()
        case "prelu":
            return nn.PReLU()
        case "elu":
            return nn.ELU()
        case "selu":
            return nn.SELU()
        case "gelu":
            return nn.GELU()
        case "sigmoid":
            return nn.Sigmoid()
        case "tanh":
            return nn.Tanh()
        case "softplus":
            return nn.Softplus()
        case "softsign":
            return nn.Softsign()
        case "hardsigmoid":
            return nn.Hardsigmoid()
        case "hardtanh":
            return nn.Hardtanh()
        case "swish":
            return nn.SiLU()
        case "mish":
            return nn.Mish()
        case _:
            raise ValueError(f"Activation function '{activation}' invalid.")


class State:
    """
    Utility class to track and store the neural network losses and weights.
    Properties are state dictionaries, attributes the keys of those dictionaries
    """

    def __init__(self):
        self._model = {}
        self._losses = {}
        self._params = {}
        self._info = {}
        self._data = {}

    def _map(self, key: str):
        match key:
            case "model":
                return self._model
            case "losses":
                return self._losses
            case "params":
                return self._params
            case "info":
                return self._info
            case "data":
                return self._data
            case _:
                raise ValueError

    def init_to_list(self, prop: str, keys: List[str]):
        """
        Initializes the class dictionaries to the right entries to lists

        Args:
            props (str): property to initialize (model, losses, params, info, data)
            keys (List(str)): list of dictionary keys to be created
        """
        prop_state = self._map(prop)
        for k in keys:
            prop_state[k] = []

    def update_lists(self, prop: str, data: dict) -> None:
        """
        Update the property with the data given

        Args:
            prop (str): property to update (model, losses, params, info, data)
            data (dict): of the form {list_name: value_to_append}
        """
        prop_state = self._map(prop)

        for k, v in data.items():
            prop_state[k].append(v)

    def update_attribute(self, prop: str, key: str, val: Any):
        """
        Update an attribute, setting its value to val
        """
        prop_state = self._map(prop)
        prop_state[key] = val

    def get(self, prop: str, key: str):
        """
        Obtain a an attribute from a given property
        """
        return self._map(prop)[key]

    def __str__(self):
        fmt = "Current state: \n"
        for prop in ["model", "losses", "params", "info"]:
            fmt += f"\tProperty {prop}:\n"
            for attr_name, attr_value in self._map(prop).items():
                if isinstance(attr_value, list):
                    fmt += f"\t\t{attr_name}: ...{attr_value[-5:]}\n"
                    continue
                fmt += f"\t\t{attr_name}: {attr_value}\n"

        return fmt

    def pop_attribute(self, prop: str, key: str) -> Any:
        """
        Remove an attribute and return it
        """
        prop_state = self._map(prop)
        return prop_state.pop(key)

    def get_attributes(self, prop: str):
        """
        Returns a list of attributes names of the given property
        """
        return list(self._map(prop).keys())

    def save(self, filepath: Path, save_weights: Optional[bool] = True):
        """
        Save the state in the specified path, optionally storing the network weights to
        restore it later.
        """
        if not save_weights:
            self.pop_attribute("model", "model_state_dict")
            self.pop_attribute("model", "optimizer_state_dict")

        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filepath: Path):
        """
        Restore the state object at the specified filepath
        """
        with open(filepath, "rb") as f:
            return pickle.load(f)

    def restore_network(self, system: ODESystem):
        """
        Restore the neural network associated with the state, if
        the weights were stored.
        """

        if "model_state_dict" not in self.get_attributes("model"):
            raise RuntimeError("State object did not save the network weights.")

        params_estimated = self.get_attributes("params")[:]
        params_estimated.remove("ode")
        config = ConfigManager.instance()

        params_to_estimate = {k: torch.zeros(size=(1,)) for k in params_estimated}

        n_hidden_layers, n_hidden_units, dropout = self._extract_layers_info()

        net = get_neural_network_class()(
            input_size=1,
            n_hidden_layers=n_hidden_layers,
            n_hidden_units=n_hidden_units,
            output_size=config.get_output_size(),
            parameters_to_estimate=params_to_estimate,
            output_variables=system.vars,
            activation=activation_function_map(config.get_activation()).to(
                config.get_device()
            ),
            dropout_probability=dropout,
        ).to(config.get_device())

        net.load_state_dict(self.get("model", "model_state_dict"))

        net.eval()

        if dropout > 0 and config.is_monte_carlo():
            net.enable_dropout()

        return net.to(config.get_device())

    def _extract_layers_info(self) -> Tuple[int, int, float]:
        """
        Extracts the information to restore the neural network from the state object

        Returns:
            Tuple(int, int, float): hidden layers, hidden units, dropout probability
        """
        model_state: dict = self.get("model", "model_state_dict")
        layers_weights = list(
            filter(
                lambda x: x.startswith("_layers") and x.endswith("weight"),
                model_state.keys(),
            )
        )
        n_hidden_layers: int = len(layers_weights)
        n_hidden_units: int = model_state[layers_weights[0]].size(
            0
        )  # matrix first layer x input size

        dropout: float = 0.0
        if "dropout" in self.get_attributes("model"):
            dropout = self.get("model", "dropout")
        else:
            logger.warning("Dropout not restored; setting it to 0")

        return n_hidden_layers, n_hidden_units, dropout
