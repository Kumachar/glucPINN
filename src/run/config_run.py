import logging
from pathlib import Path
from typing import Any, Callable, List, Optional, Dict
import multiprocessing as mp
from src.run.run import Run
from src.ode.system import ODESystem
from src.data.base_dataset import BaseDataset


logger = logging.getLogger(__name__)


class ConfigRun(Run):
    """
    Run a single PINN training on the settings from the configuration file config.yaml
    """

    def __init__(
        self,
        configs: List[Dict[str, Any]],
        system: ODESystem,
        dataset: BaseDataset,
        out_dir: Optional[Path] = None,
        name_map: Optional[Callable] = None,
    ):
        Run.__init__(self, system, dataset, out_dir)
        self._configs: List[Dict[str, Any]] = configs

        if name_map is None:
            name_map = lambda _: "state"

        self._name_map: Callable = name_map

    def run(self):
        processes: List[mp.Process] = []

        for config in self._configs:
            config.update(
                {"dir": self._out_dir, "experiment": self._name_map(config), "seed": 42}
            )

            p: mp.Process = mp.Process(target=self._train_pinn, args=(config,))
            processes.append(p)
            p.start()

            if len(processes) >= Run._MAX_P:
                for p in processes:
                    p.join()
                processes = []

        for p in processes:
            p.join()

    def _train_pinn(self, config: dict):
        self._init_logging()
        self._update_config(config)
        self.run_with_config()
