import logging
from typing import TYPE_CHECKING

import astropy.units as u
import numpy as np
from threeML.io.plotting.data_residual_plot import ResidualPlot

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from gammapy.datasets import Datasets


def _get_map_data(map_or_array):
    """Return map data as a plain NumPy array."""
    return np.asarray(getattr(map_or_array, "data", map_or_array))


def _get_dataset_mask(dataset, shape):
    """Return the combined dataset fit mask broadcast to counts shape."""
    mask = getattr(dataset, "mask", None)
    if mask is None:
        return np.ones(shape, dtype=bool)

    mask_data = _get_map_data(mask).astype(bool, copy=False)
    return np.broadcast_to(mask_data, shape)


def _reshape_energy_data(data, n_energy):
    """Represent data as (energy, spatial pixels), preserving energy first."""
    data = np.asarray(data)
    if data.size == n_energy:
        return data.reshape(n_energy, 1)
    if data.shape[0] != n_energy:
        raise ValueError(
            f"Expected energy to be the first data axis with {n_energy} bins; "
            f"got shape {data.shape}"
        )
    return data.reshape(n_energy, -1)


def _broadcast_alpha(alpha, data_shape, n_energy):
    """Broadcast the on/off acceptance ratio to the counts map shape."""
    alpha = _get_map_data(alpha)
    if alpha.ndim == 1 and alpha.size == n_energy and len(data_shape) > 1:
        alpha = alpha.reshape((n_energy,) + (1,) * (len(data_shape) - 1))
    return np.broadcast_to(alpha, data_shape)


def _poisson_deviance(counts, expected):
    """Return the per-bin Poisson deviance, including zero-count bins."""
    counts = np.asarray(counts, dtype=float)
    expected = np.asarray(expected, dtype=float)
    terms = expected - counts
    positive = counts > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        terms[positive] += counts[positive] * np.log(
            counts[positive] / expected[positive]
        )
    return 2.0 * terms


def _wstat_deviance_residuals(counts_on, counts_off, alpha, signal, mask):
    """Calculate signed, profiled Poisson-deviance residuals for WStat data.

    The background expectation in the on region is profiled independently in
    each valid on/off bin for the supplied source prediction. The returned
    residual for each energy bin is the signed square root of the summed
    on/off Poisson deviance over its valid spatial pixels.
    """
    counts_on = _get_map_data(counts_on)
    counts_off = _get_map_data(counts_off)
    signal = _get_map_data(signal)
    data_shape = counts_on.shape
    n_energy = data_shape[0]

    on = _reshape_energy_data(counts_on, n_energy)
    off = _reshape_energy_data(counts_off, n_energy)
    source = _reshape_energy_data(signal, n_energy)
    alpha = _reshape_energy_data(
        _broadcast_alpha(alpha, data_shape, n_energy), n_energy
    )
    valid = _reshape_energy_data(np.broadcast_to(mask, data_shape), n_energy).astype(
        bool
    )

    valid &= (
        np.isfinite(on)
        & np.isfinite(off)
        & np.isfinite(source)
        & np.isfinite(alpha)
        & (on >= 0)
        & (off >= 0)
        & (source >= 0)
        & (alpha > 0)
    )

    # Profile the unknown off-region background expectation b for each bin.
    # The positive root solves the derivative of the joint on/off Poisson
    # likelihood at fixed source expectation s.
    quadratic = alpha * (alpha + 1.0)
    linear = (alpha + 1.0) * source - alpha * (on + off)
    discriminant = np.maximum(
        linear**2 + 4.0 * quadratic * off * source,
        0.0,
    )
    root = np.sqrt(discriminant)
    background = np.zeros_like(source, dtype=float)
    regular = (linear < 0) & (quadratic > 0)
    background[regular] = (-linear[regular] + root[regular]) / (
        2.0 * quadratic[regular]
    )
    stable = (linear >= 0) & (quadratic > 0)
    denominator = linear[stable] + root[stable]
    background[stable] = np.divide(
        2.0 * off[stable] * source[stable],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )

    expected_on = source + alpha * background
    deviance = _poisson_deviance(on, expected_on) + _poisson_deviance(off, background)
    deviance = np.where(valid, np.maximum(deviance, 0.0), 0.0)

    # The sign indicates whether the observed on counts are above or below
    # the model prediction after profiling the background.
    difference = np.where(valid, on - expected_on, 0.0).sum(axis=1)
    residuals = np.sign(difference) * np.sqrt(deviance.sum(axis=1))
    return residuals, valid


def _masked_spectrum(data, valid):
    """Sum valid spatial pixels into an energy spectrum."""
    data = _reshape_energy_data(data, valid.shape[0])
    return np.where(valid, data, 0.0).sum(axis=1)


def plot_model(
    datasets: "Datasets",
    *args,
    **kwargs,
) -> "ResidualPlot":
    """
    Plot observed counts and the model for WStat datasets.

    Residuals are signed square roots of the profiled on/off Poisson deviance.
    Spatial pixels are summed into a spectrum after applying the dataset mask.

    :param datasets: Gammapy Datasets object containing the data and model
    :type datasets: Datasets
    :return: ResidualPlot object containing the plot
    """

    residual_plot = ResidualPlot(**kwargs)
    for dataset in datasets:
        if dataset.stat_type != "wstat":
            log.warning("Can only plot currently for datasets using wstat")
            continue

        counts_on = _get_map_data(dataset.counts)
        n_energy = dataset.counts.geom.axes["energy"].nbin
        if counts_on.shape[0] != n_energy and counts_on.size != n_energy:
            raise ValueError(
                "Counts data must have energy as its first axis for display_model()"
            )

        dataset_mask = _get_dataset_mask(dataset, counts_on.shape)
        signal = _get_map_data(dataset.npred_signal())
        background_model = _get_map_data(dataset.npred_background())
        counts_off = _get_map_data(dataset.counts_off)
        alpha = _broadcast_alpha(dataset.alpha, counts_on.shape, n_energy)

        residuals, valid = _wstat_deviance_residuals(
            counts_on,
            counts_off,
            alpha,
            signal,
            dataset_mask,
        )
        valid_energy_bins = np.any(valid, axis=1)
        if not np.any(valid_energy_bins):
            log.warning("Dataset %s has no valid bins to plot", dataset.name)
            continue

        counts_spectrum = _masked_spectrum(counts_on, valid)
        signal_spectrum = _masked_spectrum(signal, valid)
        background_spectrum = _masked_spectrum(background_model, valid)
        model_spectrum = signal_spectrum + background_spectrum

        energy_axis = dataset.counts.geom.axes["energy"]
        x = energy_axis.as_plot_center.to("keV").value[valid_energy_bins]
        xerr = [
            energy_axis.as_plot_xerr[j].to("keV").value[valid_energy_bins]
            for j in [0, 1]
        ]
        bins = energy_axis.as_plot_edges.to("keV").value
        widths = np.diff(bins)
        exposure = dataset.gti.time_sum.to(u.s).value
        scale = widths * exposure

        residual_plot.add_data(
            x,
            counts_spectrum[valid_energy_bins] / scale[valid_energy_bins],
            residuals[valid_energy_bins],
            xerr=xerr,
            yerr=(
                np.sqrt(counts_spectrum[valid_energy_bins]) / scale[valid_energy_bins]
            ),
            label=dataset.name,
            show_data=kwargs.get("show_data", True),
            linestyle="",
            marker="s",
            markersize=3,
        )

        residual_plot.add_model(
            x,
            model_spectrum[valid_energy_bins] / scale[valid_energy_bins],
            label=kwargs.get("model_label", "Expected"),
        )

    return residual_plot.finalize(
        xlabel="Energy\n(keV)",
        ylabel="Counts/keV/s",
        xscale="log",
        yscale="log",
        show_legend=kwargs.get("show_legend", True),
    )
