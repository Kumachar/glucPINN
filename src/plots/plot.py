from abc import ABC, abstractmethod
import logging
from pathlib import Path
from typing import List, Optional, Tuple

from matplotlib import pyplot as plt
import matplotlib
import matplotlib.axes
import matplotlib.figure

from src.data.config_manager import ConfigManager
from src.net.state import State

logger = logging.getLogger(__name__)


class Plot(ABC):
    """
    Plot abstract class to visualize both experimets and single solution
    plots.
    """

    _ROOT_DIR = Path("")

    def __init__(
        self,
        out_dir: Path,
        ncols: int,
        nrows: int,
        figsize: Tuple[int, int],
        save: bool = True,
    ):
        self._out_dir: Path = Plot._ROOT_DIR.joinpath(out_dir)
        self._ncols: int = ncols
        self._nrows: int = nrows
        self._figsize = figsize
        self._save = save

        self._figure: matplotlib.figure.Figure
        self._axs: matplotlib.axes.Axes

        self._figure, self._axs = plt.subplots(
            nrows=nrows, ncols=ncols, figsize=figsize
        )

        self._out_dir.mkdir(exist_ok=True, parents=True)
        self._config = ConfigManager.instance()

    @abstractmethod
    def plot(self, state_path: Path, **kwargs):
        """
        Draws and shows the plot based on the state found on state_path
        """
        raise NotImplementedError

    @staticmethod
    def get_colors() -> Tuple[str, ...]:
        """
        Gets colors to be used in each plot.
        """
        # Colors associated to SUPSI.
        return (
            "#74C244",
            "#002AA7",
            "#0090C8",
            "#FF5733",
            "#33FF57",
            "#3357FF",
            "#F1C40F",
            "#8E44AD",
            "#2ECC71",
            "#E74C3C",
            "#3498DB",
            "#1ABC9C",
            "#D35400",
        )

    def _check_args(self, args: List[str], kwargs: dict):
        """
        Ensures that the arguments to plot are given
        """
        for param in args:
            if param not in kwargs:
                raise ValueError(f"'{param}' missing as an argument.")

    def flush(self):
        """
        Clear the plot figure
        """
        self._axs.clear()

    def _extract_layers_info(self, state: State) -> Tuple[int, int]:
        """
        Return layers, units, dropout
        """
        model_state: dict = state.get("model", "model_state_dict")
        layers_weights = list(
            filter(
                lambda x: x.startswith("_layers") and x.endswith("weight"),
                model_state.keys(),
            )
        )
        n_hidden_layers: int = len(layers_weights) - 1  # consider only hidden
        n_hidden_units: int = model_state[layers_weights[0]].size(
            0
        )  # matrix first layer x input size

        dropout: Optional[float] = 0.5
        if "dropout" in state.get_attributes("model"):
            dropout = state.get("model", "dropout")
            print(dropout)
        else:
            logger.warning("Dropout not restored; setting it to 0.5")

        return n_hidden_layers, n_hidden_units, dropout

    def on_existing_axis(
        self, figure: matplotlib.figure.Figure, axes: matplotlib.axes.Axes
    ) -> "Plot":
        """
        Plot on existing axes, substituting it with the object attributes
        """
        self._axs = axes
        self._figure = figure
        return self
