from typing_extensions import override
from typing import Tuple, List, Optional
import random
import torch
import numpy as np

from src.ode.system import ODESystem
from src.data.base_dataset import BaseDataset
from src.ode.solver import Solver


def _set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


class SyntheticDataset(BaseDataset):
    def __init__(self, ode_system: ODESystem, noise_factor: float):
        BaseDataset.__init__(self, ode_system)
        self._noise_factor = noise_factor

    @override
    def get_measurement_times(self) -> torch.Tensor:
        return (
            torch.tensor(
                [
                    2,
                    4,
                    6,
                    8,
                    10,
                    12,
                    14,
                    16,
                    19,
                    22,
                    27,
                    32,
                    42,
                    52,
                    62,
                    72,
                    82,
                    92,
                    102,
                    122,
                    142,
                    162,
                    180,
                ],
                dtype=torch.float32,
                device=self._config.get_device(),
            )
            / 60
        )

    @override
    def get_initial_conditions(self) -> torch.Tensor:
        return torch.tensor([1.0, 0.0, 1.0], device=self._config.get_device())

    def _generate_from_ode(
        self, noise_factor: Optional[float] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Geenrate the synthetic data from an ODE, adding Gassian random noise

        Args:
            noise_factor (float): _description_

        Returns:
            torch.Tensor: _description_
        """

        noise_factor = noise_factor if noise_factor is not None else self._noise_factor
        solver = Solver(self._ode_system)
        y_sol: torch.Tensor = solver.solve_ivp(
            self.get_measurement_times(), self.get_initial_conditions()
        )

        # Add noise only to observed variables, other are used to check whether the PINN learns system
        noise: torch.Tensor = torch.zeros_like(y_sol, device=self._config.get_device())

        for observed_col in self._ode_system.get_variable_index(
            self._config.get_observed_variables()
        ):
            noise[:, observed_col] = (
                noise_factor
                * torch.std(y_sol[:, observed_col])
                * torch.randn(
                    y_sol[:, observed_col].shape,
                    device=self._config.get_device(),
                    dtype=torch.float32,
                )
            )

        return y_sol + noise

    def get_pinn_data(self, noise_factor: Optional[float] = None):
        return (
            self.get_measurement_times(),
            self._generate_from_ode(noise_factor),
            self.get_initial_conditions(),
        )

    def get_experiment_data(
        self, seeds: List[int], noise_factors: List[float]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generates experimental data for multiple seeds and noise factors.

        Args:
            seeds (List[int]): List of seed values.
            noise_factors (List[float]): List of noise factors.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing the times, noisy data, and initial conditions.
        """

        if not seeds or not noise_factors:
            raise ValueError("Seeds and noise_factors must be non-empty.")

        ys = torch.zeros(
            size=(
                self.get_measurement_times().shape[0],
                len(self._ode_system.vars),
                len(seeds),
                len(noise_factors),
            ),
            device=self._config.get_device(),
        )  # var x t x seeds x noises

        times = torch.zeros(
            size=(
                len(seeds),
                len(noise_factors),
                self.get_measurement_times().shape[0],
            ),
            device=self._config.get_device(),
        )
        y0s = torch.zeros(
            size=(
                len(seeds),
                len(noise_factors),
                self.get_initial_conditions().shape[0],
            ),
            device=self._config.get_device(),
        )

        for i, seed in enumerate(seeds):
            _set_seed(seed)
            for j, noise_factor in enumerate(noise_factors):
                t_exp, data_exp, y0_exp = self.get_pinn_data(noise_factor)
                times[i, j, :] = t_exp
                y0s[i, j, :] = y0_exp

                for k in range(len(self._ode_system.vars)):
                    ys[:, k, i, j] = data_exp[:, k]

        return times, ys, y0s
