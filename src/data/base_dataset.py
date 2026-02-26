import logging
import random
from typing import Dict, List, Tuple
from abc import ABC, abstractmethod
import numpy as np
import torch

from src.data.config_manager import ConfigManager
from src.ode.system import ODESystem

logger = logging.getLogger(__name__)


class BaseDataset(ABC):
    """
    Dataset parent class to both account for synthetically generated and
    clinical data.
    """

    def __init__(self, ode_system: ODESystem):
        self._config = ConfigManager.instance()
        self._ode_system = ode_system

    def reset_seed(self):
        torch.manual_seed(self._config.get_seed())
        torch.cuda.manual_seed(self._config.get_seed())
        np.random.seed(self._config.get_seed())
        random.seed(self._config.get_seed())

    @abstractmethod
    def get_measurement_times(self) -> torch.Tensor:
        """
        Returns measurement times available according to
        the ODE scaling (e.g. in hours for the scaled Bergman's model we consider)
        """
        raise NotImplementedError

    def get_parameter_initial_values(self) -> Dict[str, torch.Tensor]:
        """
        Obtain the true ODE's parameters.

        Returns:
            Dict[str, torch.Tensor]: mapping between the parameters' names and their corresponding values
        """
        parameters_names: List[str] = self._config.get_parameters_to_estimate()

        if len(parameters_names) == 0:
            return {}

        # With bounds: considering values of lean patients except the one to be estimated
        if self._config.is_scale_parameters():
            return {
                k: torch.rand(size=(1,), device=self._config.get_device())
                for k in parameters_names
            }

        bounds = self._ode_system.get_params_bounds()
        for parameter_name in parameters_names:
            if parameter_name not in bounds:
                raise KeyError(f"Bounds for parameter '{parameter_name}' not found.")

        # Initial values are the same each time the function is called for a given seed, this allows LS and PINNs to get the same initial values
        self.reset_seed()
        return {
            k: torch.rand(size=(1,), device=self._config.get_device())
            * (bounds[k][1] - bounds[k][0])
            + bounds[k][0]
            for k in parameters_names
        }

    @abstractmethod
    def get_pinn_data(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get the data in the form (t, y, y0) to be used for training the PINN
        """
        raise NotImplementedError

    @abstractmethod
    def get_initial_conditions(self) -> torch.Tensor:
        """
        Get the initial conditions to solve the IVP, for the scaled Bergman's model
        this are (1, 0, 1)
        """
        raise NotImplementedError
