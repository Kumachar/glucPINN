from typing import Dict, List, Tuple, Any
import logging
from pathlib import Path
import yaml

logger = logging.getLogger(__name__)


class ConfigManager:
    """
    Loads and manages the configuration file 'config.yaml'
    """

    _data: Dict = {}
    _instance: "ConfigManager"

    def __init__(self):
        if len(ConfigManager._data) != 0:
            raise RuntimeError("ConfigManager cannot be instantiated twice")

    @classmethod
    def instance(cls) -> "ConfigManager":
        """
        Return the instance of the manager as
        a singleton
        """
        if len(ConfigManager._data) == 0:
            cls._instance = ConfigManager()
            cls._read_data()

        return cls._instance

    @classmethod
    def _read_data(cls) -> None:
        """
        Reads the data from the config.yaml file in the data
        directory, populating the class attribute
        """
        logger.warning("Config data read")
        with open("config.yaml", "r") as f:
            ConfigManager._data = yaml.safe_load(f)

        if ConfigManager._data["n_epochs"] < ConfigManager._data["burn_in_epochs"]:
            raise ValueError("Number of epochs cannot be lower than burn-in sample")

    def get(self, key: str) -> Any:
        """
        Get attribute from the config

        Params:
            key (str): attribute key
        """
        if ConfigManager._data is None:
            raise RuntimeError("ConfigManager not instantiated yet")

        return ConfigManager._data[key]

    def get_device(self) -> str:
        return self._data["device"]

    def get_burn_in_epochs(self) -> int:
        return self._data["burn_in_epochs"]

    def get_time_start(self) -> int:
        return self._data["start"]

    def get_time_end(self) -> int:
        return self._data["end"]

    def is_monte_carlo(self) -> bool:
        return self._data["monte_carlo"]

    def get_parameters_to_estimate(self) -> List[str]:
        return (
            self._data["params_to_estimate"]
            if self._data["params_to_estimate"] is not None
            else []
        )

    def get_n_hidden_layers(self) -> int:
        return self._data["n_hidden_layers"]

    def get_n_hidden_units(self) -> int:
        return self._data["n_hidden_units"]

    def get_activation(self) -> str:
        return self._data["activation"]

    def get_output_size(self) -> int:
        return self._data["output_size"]

    def get_dir(self) -> str:
        return self._data["dir"]

    def get_observed_variables(self) -> List[str]:
        return self._data["observed_variables"]

    def get_input_size(self) -> int:
        return self._data["input_size"]

    def get_dropout_probability(self) -> float:
        return self._data["dropout_probability"]

    def get_n_pinn_points(self) -> int:
        return self._data["n_pinn_points"]

    def get_loss_weights(self) -> Tuple[float, float, float]:
        return tuple(self._data["loss_weights"])

    def get_lr(self) -> float:
        return self._data["lr"]

    def get_n_epochs(self) -> int:
        return self._data["n_epochs"]

    def get_experiment_name(self) -> str:
        return self._data["experiment"]

    def is_save_model(self) -> str:
        return self._data["save_model"]

    def get_patient(self) -> int:
        return self._data["patient"]

    def get_seeds(self) -> List[int]:
        return self._data["seeds"]

    def get_noise_factors(self) -> List[float]:
        return self._data["noise_factors"]

    def get_seed(self) -> int:
        return self._data["seed"]

    def get_noise_factor(self) -> float:
        return self._data["noise_factor"]

    def is_scale_parameters(self) -> bool:
        return self._data["scale_parameters"]

    def set(self, key: str, value: Any) -> None:
        """
        Set a config attribute to a specified value. Used mainly
        for validating the pipeline with different seeds.
        """
        if ConfigManager._data is None:
            raise RuntimeError("ConfigManager not instantiated yet")
        ConfigManager._data[key] = value

    def is_dry_run(self) -> bool:
        return self._data["dry_run"]

    def get_data_path(self) -> Path:
        return Path(self._data["data_path"])

    def get_results_path(self) -> Path:
        return Path(self._data["results_path"])
