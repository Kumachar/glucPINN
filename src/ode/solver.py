from typing import Dict, List
import torch
import numpy as np
from scipy.integrate import solve_ivp as scipy_solve_ivp
from scipy.optimize import least_squares as scipy_ls, OptimizeResult

from src.data.config_manager import ConfigManager
from src.ode.system import ODESystem


class Solver:
    def __init__(self, ode_system: ODESystem):
        self._config = ConfigManager.instance()
        self._ode_system = ode_system.copy()

    def _residuals(
        self,
        params_values: np.ndarray,
        t: torch.Tensor,
        y0: torch.Tensor,
        y: torch.Tensor,  # Observations
    ):
        params_to_estimate: Dict[str, torch.Tensor] = dict(
            zip(self._config.get_parameters_to_estimate(), params_values)
        )

        self._ode_system.update_parameters(params_to_estimate)
        current_estimate: np.ndarray = self.solve_ivp(t, y0).cpu().detach().numpy()
        obs_index: List[int] = self._ode_system.get_variable_index(
            self._config.get_observed_variables()
        )
        return (y[:, obs_index] - current_estimate[:, obs_index]).flatten()

    def least_squares(
        self,
        t: torch.Tensor,
        y: torch.Tensor,
        y0: torch.Tensor,
        initial_values: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        if len(self._config.get_parameters_to_estimate()) == 0:
            raise ValueError("Least squares with no params to estimate.")

        # Same method as PINN
        params_to_estimate: Dict[str, torch.Tensor] = initial_values
        values_to_estimate: np.ndarray = np.array(
            list(map(lambda x: x.item(), params_to_estimate.values()))
        )

        if self._config.is_scale_parameters():
            bounds = (0, 1)
        else:
            # Form ((lb, lb, lb), (ub, ub, ub))
            bounds = (
                [
                    self._ode_system.get_params_bounds()[param][0]
                    for param in params_to_estimate
                ],
                [
                    self._ode_system.get_params_bounds()[param][1]
                    for param in params_to_estimate
                ],
            )

        ls: OptimizeResult = scipy_ls(
            self._residuals,
            x0=values_to_estimate,
            args=(t, y0, y.cpu().numpy()),
            bounds=bounds,
        )

        if not ls["success"]:
            raise RuntimeError("Unsuccessful least squares")

        return dict(zip(self._config.get_parameters_to_estimate(), ls.x))

    def solve_ivp(self, t: torch.Tensor, y0: torch.Tensor) -> torch.Tensor:
        if len(t) == 0:
            raise ValueError("No evaluation points given.")

        start, end = self._config.get_time_start(), self._config.get_time_end()

        result = scipy_solve_ivp(
            self._ode_system.compute_rhs,
            [
                start,
                # From 0 to 3 is the domain of t considered for the problem. In float32 3 is converted to 3.0000002
                end + 1e-5,
            ],
            y0.cpu().numpy(),
            t_eval=list(t.cpu().numpy()),
            method="Radau",
            args=(True,),
        )

        t_solver, y = (
            torch.tensor(
                result.t, device=self._config.get_device(), dtype=torch.float32
            ),
            torch.tensor(
                result.y.T, device=self._config.get_device(), dtype=torch.float32
            ),
        )  # t same as argument

        if (
            not t_solver.size() == t.size()
            or not torch.isclose(t.cpu(), t_solver.cpu()).all()
        ):
            raise RuntimeError("Solve_ivp failed")

        return y
