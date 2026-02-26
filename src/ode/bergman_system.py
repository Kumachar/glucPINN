from typing import Tuple, Union, Dict
import torch
import numpy as np
import logging
import pandas as pd
from typing_extensions import override

from src.data.loader import Loader
from src.ode.system import ODESystem

logger = logging.getLogger(__name__)


class BergmanODESystem(ODESystem):
    def __init__(self):
        ODESystem.__init__(self)
        self._vars = ("G", "X", "I")
        self._check_existence_obs_variable()

    def compute_rhs(
        self, t: Union[torch.Tensor, float], y: torch.Tensor, ivp: bool = False
    ):
        # vars = self._extract_variables(y, self._vars, ivp)
        if ivp:
            y = y.reshape(-1, len(self.vars))
        variables = {k: y[:, i] for i, k in enumerate(self.vars)}

        dG_dt = (
            -self._params["alpha_1"]
            * (variables["G"] - self._params["G_b"] / self._params["lambda_G"])
            - self._params["alpha_3"] * variables["X"] * variables["G"]
        )  # plasma glucose concentration, scaled
        dX_dt = (
            -self._params["alpha_2"] * variables["X"] + variables["I"]
        )  # remote insulin concentration, scaled
        dI_dt = (self._params["alpha_4"] * self._params["lambda_G"]) * (
            variables["G"] - self._params["h"] / self._params["lambda_G"]
        ) * t - self._params["alpha_5"] * variables[
            "I"
        ]  # plasma insulin concentration, scaled

        if ivp:
            # Scipy wants a 1-dimensional object (from (3, 1) to (3,))
            return np.array([dG_dt, dX_dt, dI_dt]).reshape(-1)

        return torch.column_stack([dG_dt, dX_dt, dI_dt])

    def get_params_bounds(self) -> Dict[str, Tuple[float, float]]:
        bounds: Dict[str, Tuple[float, float]] = {}
        patient: int = self._config.get_patient()
        patients_params: pd.DataFrame = Loader.load_all_patients(exclude_ids=[patient])

        for param in self._config.get_parameters_to_estimate():
            means: np.ndarray = patients_params[param].to_numpy()
            bounds[param] = (np.min(means), np.max(means))

        return bounds

    def get_norm_const(self) -> Dict[str, float]:
        # normlize with the upper bound, all same scale
        return dict(map(lambda x: (x[0], x[1][1]), self.get_params_bounds().items()))

    def get_patient_parameters(self) -> Dict[str, float]:
        return Loader.load_patient_parameters(self._config.get_patient())

    @override
    def copy(self) -> "BergmanODESystem":
        system_copy = BergmanODESystem()
        system_copy.update_parameters(self.params)
        return system_copy
