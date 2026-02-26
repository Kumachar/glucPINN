"""
Helper functions for the generation of results of the parameter estimation with the synthetic data.
"""

import pandas as pd
import torch
import matplotlib.pyplot as plt
from typing import List

from src.data.config_manager import ConfigManager
from src.ode.bergman_system import BergmanODESystem
from src.ode.system import ODESystem
from src.data.synthetic_datset import SyntheticDataset
from src.plots.plot import Plot
from src.data.base_dataset import BaseDataset
from src.run.metrics import *
from src.net.state import State
from src.ode.solver import Solver


def compute_metrics(system: ODESystem, data_frame: pd.DataFrame):
    """
    Compute the absolute deviations of system parameters from their initial values.

    Args:
        system (ODESystem)
        data_frame (pd.DataFrame): Results data frame containing the
        estimated parameters

    Returns:
        pd.DataFrame: A DataFrame where relevant columns have been updated to store
        the absolute deviation from the corresponding initial parameter values.
    """

    metrics_data = data_frame.copy()

    for param_name, param_value in system.get_initial_params().items():
        # select solely the columns associated to the estimated parameter of interest
        cols = [
            x
            for x in metrics_data.columns
            if x.startswith(param_name) and x.split("_")[-1] in ["pinn", "ls"]
        ]
        if len(cols) == 0:
            continue

        metrics_data[cols] = (
            metrics_data[cols] - param_value
        ).abs()  # root mean squared error of the 1-d param vector
    return metrics_data


def melt_results(results: pd.DataFrame):
    """
    Reshape the results DataFrame into a long format for analysis.

    Args:
        results (pd.DataFrame): A DataFrame containing parameter estimation results.

    Returns:
        pd.DataFrame: A melted DataFrame with columns:
            - "seed": The seed value.
            - "noise_factor": The noise factor (converted to percentage).
            - "n_parameters": The number of parameters.
            - "parameter_type": The original column name from `results`.
            - "deviation": The corresponding value from `results`.
            - "parameter": The base parameter name (excluding "_pinn" or "_ls").
            - "type": The estimation method ("PINN" or "LS").

    """

    melted_results = results.melt(
        id_vars=["seed", "noise_factor", "n_parameters"],
        value_vars=[
            col
            for col in results.columns
            if col.endswith("_pinn") or col.endswith("_ls")
        ],
        var_name="parameter_type",
        value_name="deviation",
    )

    melted_results["parameter"] = melted_results["parameter_type"].apply(
        lambda x: "_".join(x.split("_")[:-1])
    )
    melted_results["type"] = melted_results["parameter_type"].apply(
        lambda x: x.split("_")[-1].upper()
    )
    melted_results["noise_factor"] = (melted_results["noise_factor"] * 100).astype(int)
    return melted_results


def plot_data(
    noiseless_dataset: BaseDataset,
    config: ConfigManager,
    ts: torch.Tensor,
    ys: torch.Tensor,
):
    t_zero, y_zero, _ = noiseless_dataset.get_pinn_data()
    fig = plt.figure(figsize=(12, 4))

    plt.plot(
        t_zero.cpu(), y_zero[:, 0].cpu(), label="Real Value", color="k", linewidth=3
    )

    for i in range(ys.shape[2]):
        t = ts[i, 0, :]
        y = ys[:, 0, i, 0]
        plt.scatter(t.cpu(), y.cpu(), label="Synthetic Data" if i == 0 else "")

    plt.title(
        f"Synthetic Data (Noise factor: {0.15}$\\cdot \\sigma_G$)",
        fontsize=16,
        fontweight="bold",
    )
    plt.ylabel("Glucose Values", fontweight="bold", fontsize=14)

    plt.xlabel("Time [h]", fontweight="bold", fontsize=14)
    plt.tight_layout()
    plt.legend()
    fig.savefig(config.get_results_path().joinpath("data.png"))


def plot_solution(
    system: ODESystem,
    config: ConfigManager,
    ys: np.ndarray,
    t_real: torch.Tensor,
    t_data: torch.Tensor,
    y_real: torch.Tensor,
    y_data: torch.Tensor,
):
    """
    Plot and save the glucose, insulin and remote insulin estimated curves.
    """
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True, sharey=True)
    colors = Plot.get_colors()
    labels = {"G": "Glucose", "X": "Remote Insulin", "I": "Insulin"}

    for i, ax in enumerate(axes):
        ax.plot(
            t_real,
            y_real[:, i],
            color=colors[i],
            label="Reference Solution",
            linewidth=2,
            zorder=3,
        )

        for j in range(ys.shape[0]):
            ax.plot(
                t_real,
                ys[j, :, i],
                alpha=0.1,
                color=colors[i],
                label="PINN Estimates" if j == 0 else "",
                zorder=2,
            )

        ax.set_title(labels[system.vars[i]], fontsize=16, fontweight="bold")

        if i == 2:
            ax.set_xlabel("Time (Hours)", fontsize=14, fontweight="bold")

        if i == 1:
            ax.set_ylabel("Scaled Outputs", fontsize=14, fontweight="bold")

        if i == 0:
            std = 0.15 * y_data[:, 0].std().cpu()

            for j in range(len(t_data)):
                ax.vlines(
                    x=t_data[j].cpu(),
                    ymin=y_data[j, 0] - 1.96 * std,
                    ymax=y_data[j, 0] + 1.96 * std,
                    colors="k",
                    linewidth=1.5,
                    alpha=0.6,
                    zorder=1,
                )

        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(fontsize=12, loc="best")

    fig.suptitle(
        "PINN Approximation to the Data and the ODEs", fontsize=18, fontweight="bold"
    )
    plt.tight_layout()
    fig.savefig(config.get_results_path().joinpath("solution.png"))


def get_mse_curves_table(system: ODESystem, config: ConfigManager, y0: torch.Tensor):
    """
    Compute the Mean Squared Error (MSE) of the estimated curves and the real one.
    The states of the trained neural networks are saved a priori with the SeedsRun.

    Args:
        system (ODESystem):
        config (ConfigManager):
        y0 (torch.Tensor): The initial state tensor for solving the system.

    Returns:
        pd.DataFrame
    """

    def _mse(y, y_hat):
        return torch.mean((y - y_hat) ** 2)

    t = torch.linspace(0, 3, 200, device=config.get_device())
    y = Solver(system).solve_ivp(t, y0)

    experiment_states = filter(
        lambda x: x.suffix == ".pkl",
        config.get_results_path().joinpath("states").glob("*"),
    )
    mses = {k: [] for k in list(system.vars) + ["overall"]}

    for state_path in experiment_states:
        net = State.load(state_path).restore_network(system=system)
        y_hat = net(t)
        mses["overall"].append(_mse(y, y_hat).item())
        for i, var in enumerate(system.vars):
            mses[var].append(_mse(y[:, i], y_hat[:, i]).item())

    return pd.DataFrame(
        {k: [np.mean(mses[k]), np.std(mses[k])] for k in mses.keys()},
        index=["Mean", "Std"],
    ).T


def get_metrics_table(
    system: ODESystem, results: pd.DataFrame, parameters_names: List[str]
):
    """
    Compute and save a metrics table summarizing relative bias and relative standard deviation
    for parameter estimates.

    Args:
        system (ODESystem): An ODE system object that provides patient-specific parameters.
        results (pd.DataFrame): A DataFrame containing estimated parameter values,
            with columns named in the format `<param_name>_pinn` and `<param_name>_ls`.
        parameters_names (List[str]): A list of parameter names to include in the table.

    Returns:
        pd.DataFrame: A formatted table containing:
            - "Metric": The type of metric (Relative Bias or Relative SD).
            - "Method": The estimation method ("PINN" or "NLS").
            - Columns for each parameter, displaying the computed metric values.

    """

    table = pd.DataFrame()

    for param in parameters_names:
        metrics = {
            "relative_bias_pinn": relative_bias(
                results[f"{param}_pinn"], value=system.get_patient_parameters()[param]
            ),
            "relative_bias_ls": relative_bias(
                results[f"{param}_ls"], value=system.get_patient_parameters()[param]
            ),
            "relative_emp_se_pinn": relative_empirical_se(
                results[f"{param}_pinn"], value=system.get_patient_parameters()[param]
            ),
            "relative_emp_se_ls": relative_empirical_se(
                results[f"{param}_ls"], value=system.get_patient_parameters()[param]
            ),
        }
        table[param] = pd.Series(metrics)

    table = table.reset_index()
    table["Method"] = (
        table["index"]
        .str.split("_")
        .apply(lambda x: "NLS" if x[-1].upper() == "LS" else x[-1].upper())
    )
    table["Metric"] = (
        table["index"].str.split("_").apply(lambda x: " ".join(x[:-1]).title())
    )
    table = table.set_index(["Metric", "Method"]).drop("index", axis=1)[
        list(parameters_names)
    ]
    table = table.T.rename({"Relative Emp Se": "Relative SD"}, axis=1)
    table.columns.names = ["", ""]
    return table


def generate_results():
    """
    Generate and save results for parameter estimation.

    This function processes the results of a SeedsRun by:
    - Computing and saving a metrics table for estimated parameters.
    - Plot and save the glucose, insulin and remote insulin estimated curves.
    - Computing and saving a table of mean squared error (MSE) values.

    Side Effects:
        Saves two .csv files (inside the config.yaml "results_path"):
            - "estimation_results.csv"
            - "mse.csv"
        Saves two .png files:
            - Plot of the solution
            - Plot of the data used for the SeedsRun

    Returns:
        None

    Raises:
        FileNotFoundError: If required data files are missing.
        KeyError: If expected parameter columns are missing in the results DataFrame.
        RuntimeError: If the solver fails to integrate the system.
    """

    config = ConfigManager.instance()
    system = BergmanODESystem()
    noiseless_dataset = SyntheticDataset(system, noise_factor=0)

    results = pd.read_csv(config.get_results_path().joinpath("results.csv")).drop(
        "Unnamed: 0", axis=1
    )
    ts, ys, y0s = torch.load(
        config.get_data_path(), map_location=torch.device(config.get_device())
    )
    y0 = y0s[0].squeeze(0)
    print(y0s.shape)
    print(y0.shape)

    estimated_params = set(
        map(
            lambda x: "_".join(x.split("_")[:-1]),
            filter(
                lambda x: x not in ["seed", "noise_factor", "n_parameters"],
                results.columns,
            ),
        )
    )

    # solution plot
    t = torch.linspace(0, 3, 2000, device=config.get_device())
    y_real = Solver(system).solve_ivp(t, y0)
    t_real = t.cpu()
    y_real = y_real.cpu()

    y_hats = []
    for _, result in results.iterrows():
        params = {}
        for param in estimated_params:
            params[param] = result[f"{param}_pinn"]

        system.update_parameters(params)
        y_hat = Solver(system).solve_ivp(t, y0)
        y_hats.append(y_hat.cpu().numpy())

    system.reset_parameters()
    y_hats = np.array(y_hats)

    t_data = noiseless_dataset.get_measurement_times()
    y_data = Solver(system).solve_ivp(t_data, y0).cpu()

    plot_data(noiseless_dataset, config, ts, ys)
    plot_solution(system, config, y_hats, t_real, t_data, y_real, y_data)

    # generation of the result table
    metrics_table = get_metrics_table(system, results, estimated_params)
    metrics_table.to_csv(config.get_results_path().joinpath("estimation_results.csv"))

    mse_table = get_mse_curves_table(system, config, y0)
    mse_table.to_csv(config.get_results_path().joinpath("mse.csv"))
