import numpy as np


def bias(estimates, value):
    return np.mean(estimates) - value


def relative_bias(estimates, value):
    return (np.mean(estimates) - value) / value


def empirical_se(estimates):
    return np.std(estimates)


def relative_empirical_se(estimates, value):
    return np.std(estimates) / value


def relative_mse(estimates, value):
    rel_bias = relative_bias(estimates, value)
    rel_emp_se = relative_empirical_se(estimates, value)
    return rel_bias**2 + rel_emp_se**2


def mse(estimates, value):
    return bias(estimates, value) ** 2 + empirical_se(estimates) ** 2


def avg_width_95ci(lower_bounds, upper_bounds):
    return np.mean(upper_bounds - lower_bounds)


def coverage_probability(lower_bounds, upper_bounds, value):
    return (lower_bounds <= value <= upper_bounds).mean()


def sd_width(estimates, lower, upper):
    return np.std(estimates) / (upper - lower)
