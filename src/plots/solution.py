from pathlib import Path
from typing import Dict, Tuple
import torch
from src.net.ad import forward_mode_ad
from src.net.state import State
from src.ode.system import ODESystem
from src.plots.plot import Plot
from src.ode.solver import Solver
import logging

logger = logging.getLogger(__name__)


class SolutionPlot(Plot):
    def __init__(self, out_dir: Path, figsize: Tuple[int, int], save: bool = True):
        Plot.__init__(self, out_dir, 1, 1, figsize, save)

    def _label_map(self, var: str) -> Tuple[str, str]:
        return {
            "G": ("Glucose", "Estimated Glucose"),
            "I": ("Insulin", "Estimated Insulin"),
            "X": ("Remote Insulin", "Estimated Remote Insulin"),
        }[var]

    def plot(self, state_path: Path, **kwargs) -> None:
        print(state_path)
        if not state_path.exists():
            raise FileNotFoundError(f"State not found at: {state_path}")
        self._check_args(args=["title", "system", "monte_carlo"], kwargs=kwargs)

        system: ODESystem
        title: str
        monte_carlo: bool

        system, title, monte_carlo = (
            kwargs["system"],
            kwargs["title"],
            kwargs["monte_carlo"],
        )
        t: torch.Tensor = torch.linspace(0, 3, 1000, device=self._config.get_device())
        state: State = State.load(state_path)
        y0: torch.Tensor = state.get("data", "y0")
        y: torch.Tensor = Solver(system).solve_ivp(t, y0)

        net = state.restore_network(system=system)

        y_hat: Dict[str, torch.Tensor] = net.predict(t)

        t_data: torch.Tensor = state.get("data", "t")
        data: torch.Tensor = state.get("data", "data")

        if monte_carlo:
            statistics = net.compute_statistics(y_hat)

        for i, var in enumerate(system.vars):
            if var not in system.vars:
                continue

            true_label, estimated_label = self._label_map(var)

            self._axs.plot(
                t.cpu().detach(),
                y[:, i].cpu().detach(),
                color=self.get_colors()[i],
                label=f"{true_label}",
            )

            self._axs.plot(
                t.cpu(),
                y_hat[var].cpu().detach()
                if not monte_carlo
                else y_hat[var].mean(dim=(0,)).cpu().detach(),
                linestyle="dashed",
                color=self.get_colors()[i],
                label=f"{estimated_label}",
            )

            if monte_carlo:
                self._axs.fill_between(
                    t.cpu().detach(),
                    (statistics[var][0] - 3 * statistics[var][1]).cpu().detach(),
                    (statistics[var][0] + 3 * statistics[var][1]).cpu().detach(),
                    alpha=0.3,
                    label=f"$\mu_{{{var}}} + 3 \cdot \sigma$",
                    color=self.get_colors()[i],
                )

        for var_index in system.get_variable_index(
            self._config.get_observed_variables()
        ):
            self._axs.scatter(
                t_data.cpu(),
                data[:, var_index].cpu(),
                color="black",
                marker="x",
                label="Data points",
            )

        self._figure.suptitle(title, fontsize=20, fontweight="bold")
        self._axs.set_xlabel("Time (Hours)", fontsize=16, fontweight="bold")
        self._axs.set_ylabel("Scaled Outputs", fontsize=16, fontweight="bold")
        self._axs.legend(fontsize=12, loc="best")
        self._axs.grid(True, linestyle="--", alpha=0.7)

        if self._save:
            self._figure.tight_layout()
            logger.info(
                "Saving figure into: %s",
                self._out_dir.joinpath("solution_" + state_path.stem),
            )
            self._figure.savefig(self._out_dir.joinpath("solution_" + state_path.stem))

    def plot_rhs(self, state_path: Path, **kwargs):
        self._check_args(args=["t", "title", "system"], kwargs=kwargs)

        t: torch.Tensor
        title: str
        system: ODESystem

        t, title, system = kwargs["t"], kwargs["title"], kwargs["system"]

        state: State = State.load(state_path)

        net = state.restore_network(system=system)

        solved_ivp = Solver(system).solve_ivp(
            t, y0=torch.tensor([1, 0, 1], device=self._config.get_device())
        )
        ode_rhs: torch.Tensor = system.compute_rhs(t, solved_ivp)
        dout_dt: torch.Tensor = forward_mode_ad(net, t)[:, net.get_ode_output_indexes()]

        for i, key in enumerate(system.vars):
            if key not in system.vars:
                continue

            self._axs.plot(
                t.cpu().detach(),
                ode_rhs[:, i].cpu().detach(),
                color=self.get_colors()[i],
                linestyle="dashed",
                label=f"$y_{{{key}}}$",
            )

            self._axs.plot(
                t.cpu(),
                dout_dt[:, i].cpu().detach(),
                color=self.get_colors()[i],
                label=f"$\\hat{{y}}_{{{key}}}$",
            )

        self._figure.suptitle(title, fontsize=14)
        self._axs.set_xlabel("Time [h]", fontsize=12)
        self._axs.set_ylabel("Gradients w.r.t. time", fontsize=12)
        self._axs.legend(fontsize=10, loc="best")
        self._axs.grid(True, linestyle="--", alpha=0.7)
        self._axs.set_ylim(-5, 1)

        self._figure.tight_layout()
        self._figure.savefig(
            self._out_dir.joinpath("solution_" + state_path.stem + "_rhs")
        )
