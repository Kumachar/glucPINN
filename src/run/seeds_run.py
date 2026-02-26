import logging
from multiprocessing.managers import ListProxy
from pathlib import Path
from typing import List, Optional, Dict, Tuple
import multiprocessing as mp

import pandas as pd
import torch
import tqdm

from src.run.run import Run
from src.ode.system import ODESystem
from src.data.base_dataset import BaseDataset
from src.ode.solver import Solver

logger = logging.getLogger(__name__)


class SeedsRun(Run):
    """
    Run N PINNs trainings on multiple data simulated by different random noise seeds.
    """

    def __init__(
        self,
        system: ODESystem,
        dataset: BaseDataset,
        data_path: Path,
        seeds: List[int],
        noise_factors: List[float],
        out_dir: Optional[Path] = None,
        increasing_parameters: bool = False,
    ):
        Run.__init__(self, system, dataset, out_dir)
        self._data_path = data_path
        self._seeds = seeds
        self._noise_factors = noise_factors
        self._increasing_parameters = increasing_parameters

    def run(self):
        logger.debug("Looking for data at: %s", self._data_path)

        # Generate the data if the data_path does not contain it
        if not self._data_path.exists():
            logger.info("Generating data in %s", self._data_path)
            times, ys, y0s = self._dataset.get_experiment_data(
                self._seeds, self._noise_factors
            )
            torch.save((times, ys, y0s), self._data_path)

        else:
            logger.info("Loading data from %s", self._data_path)
            times, ys, y0s = torch.load(self._data_path)

        # To look at the effects on increasing parameters to be estimated on the results
        if self._increasing_parameters:
            ode_parameters = list(self._ode_system.get_patient_parameters().keys())
            baseline = ["p1", "p2", "p3"]

            for param in baseline + ["lambda_G", "lambda_t"]:
                ode_parameters.remove(param)

            ode_parameters = sorted(ode_parameters)
            params_to_estimate_combinations = [
                baseline + ode_parameters[:i] for i in range(0, len(ode_parameters) + 1)
            ]  # All

        else:
            params_to_estimate_combinations = [
                self._config.get_parameters_to_estimate()
            ]

        config_to_update = {"dir": self._out_dir, "save_model": True}

        experiments = []  # Contains the experiments data in the form (config_to_update, (t, y, y0))
        device_counter = 0  # Naive way to spread workload

        # Add experiments based on different seeds and noise_factors
        # (% of the standard deviation of the latent variable to be added as noise)
        for params_to_estimate in params_to_estimate_combinations:
            for i, seed in enumerate(self._seeds):
                for j, noise_factor in enumerate(self._noise_factors):
                    experiments.append(
                        (
                            {
                                "params_to_estimate": params_to_estimate,
                                "experiment": f"{seed}_{noise_factor}",
                                "device": f"cuda:{device_counter % 3}"
                                if self._config.get_device() != "cpu"
                                else "cpu",
                                "seed": seed,
                                "noise_factor": noise_factor,
                            },
                            (times[i, j, :], ys[:, :, i, j], y0s[i, j, :]),
                        )
                    )

                    device_counter += 1

        # Run the experiment with a SyncManager holding the shared data structure
        # for the results

        with mp.Manager() as manager:
            shared_data = manager.list()
            processes: List[mp.Process] = []

            try:
                for info, data in tqdm.tqdm(experiments):
                    config_to_update.update(info)

                    p: mp.Process = mp.Process(
                        target=self._run_process,
                        args=(shared_data, config_to_update, data),
                    )
                    processes.append(p)
                    p.start()

                    if len(processes) >= Run._MAX_P:
                        for p in processes:
                            p.join()
                        processes = []

                for p in processes:
                    p.join()

            except KeyboardInterrupt:
                for p in processes:
                    p.kill()

            results = pd.concat(shared_data, axis=1).T
            results.to_csv(self._out_dir.joinpath("results.csv"))

    def _run_process(
        self,
        shared_data: ListProxy,
        config: Dict,
        data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ):
        """
        Run the process with its associated experiment. Generate both
        results for the pinn and for the non-linear least squares to
        compare results
        """
        self._init_logging(file_name="experiment.log")
        self._update_config(config)

        # move to correct gpu
        t, y, y0 = data
        t = t.to(config["device"])
        y = y.to(config["device"])
        y0 = y0.to(config["device"])
        data = (t, y, y0)

        logger.info(
            "Running: %s, %s for %s",
            config["seed"],
            config["noise_factor"],
            config["params_to_estimate"],
        )
        exp = {
            "seed": config["seed"],
            "noise_factor": config["noise_factor"],
            "n_parameters": len(config["params_to_estimate"]),
        }

        # Pinn
        pinn, _ = self._train_pinn(data)
        estimated_params = {
            f"{k}_pinn": v.item()
            for k, v in pinn.neural_network.get_estimated_parameters().items()
        }
        exp.update(estimated_params)

        logger.info(
            "PINN training for seed: %d and noise factor: %f ended",
            config["seed"],
            config["noise_factor"]
        )

        # Least squres
        solver = Solver(self._ode_system)

        try:
            logger.info(
                "Least Squares initial values: %s",
                self._dataset.get_parameter_initial_values(),
            )

            estimated_ls_params = {
                f"{k}_ls": v
                for k, v in solver.least_squares(
                    t, y, y0, self._dataset.get_parameter_initial_values()
                ).items()
            }
            exp.update(estimated_ls_params)
        except RuntimeError as e:
            logger.error(
                "%s with seed %s and %s", e, config["seed"], config["noise_factor"]
            )

        shared_data.append(pd.Series(exp))

    def _train_pinn(self, data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
        return self.run_with_config(external_data=data)
