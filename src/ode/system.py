from abc import abstractmethod, ABC
import torch
from typing import Optional, Union, Dict, Tuple
from typing import List
import logging
from src.data.config_manager import ConfigManager


logger = logging.getLogger(__name__)


class ODESystem(ABC):
    """
    The ODE System abstract class is the superclass defining common attributes and utilitiy
    for the system of ordinary differential equations that should be solved by the physics-
    informed neural network
    """

    _vars: Tuple[str, ...]

    def __init__(self, params: Optional[Dict[str, torch.Tensor]] = None):
        self._config = ConfigManager.instance()

        if params is None:
            params = self.get_patient_parameters()

        self._params: Dict[str, float] = params

    def update_parameters(self, params_to_update: Dict[str, float]) -> None:
        """
        Update the parameters of the ODE

        Args:
            params_to_update (Dict[str, float]): dictionary containing the values of
            the parameters to be updated

        Raises:
            ValueError: If a parameter not associated with the ODE is passed as key of the dictionary
        """
        for k, v in params_to_update.items():
            if self._params.get(k) is None:
                raise ValueError(
                    f"{k} not found in current parameters in the system of ODEs"
                )
            self._params[k] = v

    def reset_parameters(self):
        self._params = self.get_patient_parameters()

    @abstractmethod
    def get_params_bounds(self) -> Dict[str, Tuple[float, float]]:
        """
        Computes the bounds of the parameters of the ODE that have to be
        estimated.

        Returns:
            Dict[str, Tuple[float, float]]: Dictionary containing the bounds in the form {param: (lower, upper)}
        """
        ...

    @abstractmethod
    def compute_rhs(
        self, t: Union[torch.Tensor, float], y: torch.Tensor, ivp: bool = False
    ):
        """
        Contains the actual system of ODE.
        The computed value is the right-hand side of the ODE, used to compute the offset
        with the gradient of the physics-informed neural network.

        Args:
            t (Union[torch.Tensor, float]): measurement times.
            y (torch.Tensor): Variable values associated to the times passed.
            ivp (bool, optional): In case of solving the initial value problem associated to the ODE,
            we use the scipy library accepting only numpy arrays. Thus, in that case the return value should be an np.ndarray.Defaults to False.

        Returns:
            Either an np.ndarray if ivp is set to true or a torch.Tensor.
            The shape is the same as for y. (timesteps, variables)
        """
        raise NotImplementedError

    @abstractmethod
    def get_patient_parameters(self):
        """
        Returns the true parameters' values from the orginal Bergman's paper.
        """
        raise NotImplementedError

    def get_variable_index(self, variables: List[str]) -> List[int]:
        """
        Maps the variables names (G, X, I) in case of the Bergman's minimal model to the
        output column index

        Args:
            variables (List[str])

        Raises:
            IndexError: The name of one variable given as input is not associated with the
            currently considered ODE system.

        Returns:
            List[int]: Indexes of the given variables
        """
        indexes: List[int] = []
        for var in variables:
            if var not in self._vars:
                raise IndexError(
                    f"Variable {var} not contained in the system's variables"
                )
            indexes.append(self._vars.index(var))
        return indexes

    @property
    def params(self) -> Dict[str, float]:
        return self._params

    @property
    def vars(self) -> Tuple[str, ...]:
        return self._vars

    def _check_existence_obs_variable(self) -> None:
        for obs_var in self._config.get_observed_variables():
            if obs_var not in self.vars:
                raise ValueError(
                    f"Observed variable {obs_var} not in system variables {self.vars}"
                )

    @abstractmethod
    def copy(self) -> "ODESystem":
        raise NotImplementedError
