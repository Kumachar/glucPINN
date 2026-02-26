import logging
from abc import abstractmethod, ABC
from pathlib import Path
from typing import Optional, Dict, Tuple
import torch
import numpy as np
import random


from src.data.base_dataset import BaseDataset
from src.net.pinn import PINN
from src.ode.system import ODESystem
from src.data.config_manager import ConfigManager
from src.net.state import State, get_neural_network_class, activation_function_map

logger = logging.getLogger(__name__)


class Run(ABC):
    """
    Run the PINN pipeline, with at most _MAX_P processes in case of
    a simulation experiment.
    """

    _MAX_P = 50  # Number of maximum parallel processes

    def __init__(
        self,
        ode_system: ODESystem,
        dataset: BaseDataset,
        out_dir: Optional[Path] = None,
    ):
        self._config = ConfigManager.instance()

        if out_dir is None:
            out_dir = Path("")

        self._out_dir: Path = out_dir
        self._out_dir.mkdir(exist_ok=True)
        if self._config.is_save_model():
            self._out_dir.joinpath("states").mkdir(exist_ok=True)

        self._ode_system: ODESystem = ode_system
        self._dataset: BaseDataset = dataset

    @abstractmethod
    def run(self):
        """
        Runs the pipeline. This could be for example spawning processes in case
        of a simulation study
        """
        raise NotImplementedError

    def run_with_config(
        self,
        external_data: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ):
        """
        Generates data, trains the PINN and saves its state based on the configuration file
        possibly modified in the run method.

        Args:
            external_data (Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
                if the data has been previously generated, this can be given as argument in the
                form (t, y, y0), the same returned by the generation procedures.
        """
        params_to_estimate: Dict[str, torch.Tensor] = (
            self._dataset.get_parameter_initial_values()
        )

        if self._config.is_scale_parameters():
            logger.info("Normalized parameters. Bounds (0, 1)")
        else:
            logger.info(
                "Parameter bounds are: %s", self._ode_system.get_params_bounds()
            )

        logger.info("PINN parameter initial values are :%s", params_to_estimate)

        if external_data is not None:
            t, y, y0 = external_data
        else:
            t, y, y0 = self._dataset.get_pinn_data()

        logger.info(
            "Selecting %s from data: original shape %s",
            self._config.get_observed_variables(),
            y.shape,
        )

        # Exclude data not observed (X, I for the Bergman's model)
        observed_y = y[
            :,
            self._ode_system.get_variable_index(self._config.get_observed_variables()),
        ]
        logger.info("Selected shape %s", observed_y.shape)

        neural_network = get_neural_network_class()(
            input_size=self._config.get_input_size(),
            output_size=self._config.get_output_size(),
            n_hidden_units=self._config.get_n_hidden_units(),
            n_hidden_layers=self._config.get_n_hidden_layers(),
            parameters_to_estimate=params_to_estimate,
            activation=activation_function_map(self._config.get_activation()),
            dropout_probability=self._config.get_dropout_probability(),
            output_variables=self._ode_system.vars,
        )

        pinn: PINN = PINN(ode_system=self._ode_system, neural_network=neural_network)

        state: State = pinn.train(
            t=t,
            observed_data=observed_y,
            y0=y0,
            n_points_pinn=self._config.get_n_pinn_points(),
            col_vars=self._ode_system.get_variable_index(
                self._config.get_observed_variables()
            ),
            loss_weights=self._config.get_loss_weights(),
            lr=self._config.get_lr(),
            epochs=self._config.get_n_epochs(),
        )

        state.update_attribute("data", "t", t)
        state.update_attribute("data", "y_hat", pinn.neural_network(t))

        state.update_attribute("data", "data", observed_y)
        state.update_attribute("data", "data_aux", y0)
        state.update_attribute("data", "y0", self._dataset.get_initial_conditions())

        # Save the state
        if self._config.is_save_model():
            state.save(
                self._out_dir.joinpath("states").joinpath(
                    f"{self._config.get_experiment_name()}.pkl"
                )
            )
            logger.debug(
                "Saving model to %s",
                self._out_dir.joinpath("states").joinpath(
                    f"{self._config.get_experiment_name()}.pkl"
                ),
            )

        return pinn, state

    def _update_config(self, config_to_update: dict):
        """
        Update the config and sets the random seed based on the specific experiment.
        """
        ConfigManager.instance()
        torch.manual_seed(config_to_update["seed"])
        np.random.seed(config_to_update["seed"])
        random.seed(config_to_update["seed"])

        for k, v in config_to_update.items():
            self._config.set(k, v)

    def _init_logging(self, file_name: str | None = None):
        """
        Initializes the logger for the experiment.
        """
        kwargs = {
            "level": logging.INFO,
            "format": "%(asctime)s.%(msecs)03d %(levelname)s %(module)s - %(funcName)s: %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S",
        }

        if file_name:
            kwargs["filename"] = f"logs/{file_name}"
            kwargs["filemode"] = "a"

        logging.basicConfig(**kwargs)
