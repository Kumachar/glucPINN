from csv import DictReader
import csv
from typing import Dict, List, Optional
import pandas as pd


class Loader:
    LEAN_IDS = (1, 2, 3, 4, 5, 6, 7, 8)
    OBESE_IDS = (9, 10, 11, 12, 13, 14, 15, 16, 17, 18)

    @staticmethod
    def load_patient_parameters(patient: int) -> Dict[str, float]:
        """
        Loads parameters for a specific patient.

        Args:
            patient (int): The ID of the patient.

        Returns:
            Dict[str, float]: A dictionary mapping parameter names to their values.

        Raises:
            ValueError: If the patient ID is not found or if the data is invalid.
        """

        data = Loader.load_all_patients(exclude_ids=[])
        patient_data = data.loc[data["id"] == patient]

        if patient_data.empty:
            raise ValueError(f"Patient ID {patient} not found in the data.")

        try:
            return {k: float(v) for k, v in patient_data.iloc[0].to_dict().items()}

        except (ValueError, TypeError) as e:
            raise ValueError(f"Invalid data for patient ID {patient}: {e}")

    @staticmethod
    def load_all_patients(exclude_ids: Optional[List] = None) -> pd.DataFrame:
        """
        Loads data for all patients from a CSV file.

        Args:
            exclude_ids (Optional[List[int]]): List of patient IDs to exclude.

        Returns:
            pd.DataFrame: A DataFrame containing the patient data.

        Raises:
            FileNotFoundError: If the CSV file does not exist.
            KeyError: If required columns are missing in the CSV file.
        """

        try:
            data = pd.read_csv("data/Bergman_subjects.csv")
        except FileNotFoundError as e:
            raise e

        data = pd.read_csv("data/Bergman_subjects.csv").rename(
            {"G_0": "lambda_G"}, axis=1
        )

        lambda_t: int = 60

        data["alpha_1"] = data["p1"] * lambda_t * 1e-2
        data["alpha_2"] = lambda_t * data["p2"] * 1e-2
        data["alpha_3"] = data["p3"] * 1e-6 * (lambda_t**2) * data["I_0"]
        data["alpha_4"] = (data["gamma"] * 1e-3 * (lambda_t**2)) / data["I_0"]
        data["alpha_5"] = lambda_t * data["n"]

        if exclude_ids is not None:
            data = data.loc[~data["id"].isin(exclude_ids)]

        return data

    @staticmethod
    def load_lean_patients(exclude_ids: Optional[List] = None) -> pd.DataFrame:
        """
        Loads data for lean patients. Needed for
        the bounds estimation in the Bergman's model simulation study

        Args:
            exclude_ids (Optional[List[int]]): List of patient IDs to exclude.

        Returns:
            pd.DataFrame: A DataFrame containing the lean patient data.
        """
        data = Loader.load_all_patients()
        lean_data = data.loc[data["id"].isin(Loader.LEAN_IDS)]

        if exclude_ids:
            return lean_data.loc[~lean_data["id"].isin(exclude_ids)]

        return lean_data
