"""Ramp fitting with the reset level as an extra resultant.

`ResetRampFitStep` builds the stcal ``RampData`` exactly as the jwst
``ramp_fit`` step does, then calls `snowblind.likely_fit_reset.likely_ramp_fit_reset`
instead of ``stcal.ramp_fitting.ramp_fit`` and assembles the rate and
rateints products with the jwst step's own helpers.  The two diagnostic
planes of the fit, ``used_reset`` and ``d0_resid``, are written to a
separate ``_resetfit.asdf`` product when ``save_opt`` is set; they are not
attached to the cube model.
"""
import copy
import logging

import asdf
import numpy as np
from jwst import datamodels
from jwst.lib.pipe_utils import match_nans_and_flags
from jwst.ramp_fitting.ramp_fit_step import (
    create_image_model,
    create_integration_model,
    get_reference_file_subarrays,
)
from .step import Step, _history
from stcal.ramp_fitting.ramp_fit import create_ramp_fit_class
from stdatamodels.jwst.datamodels import dqflags

from . import readout
from .likely_fit_reset import MIN_NGROUPS, likely_ramp_fit_reset, likely_ramp_fit_reset_blocks, searches_jumps
from .reset_calib import (  # noqa: F401  superbias_difference is re-exported
    add_history,
    default_calibration,
    read_calibration,
    superbias_basename,
    superbias_difference,
)

__all__ = ["ResetRampFitStep", "write_resetfit"]

log = logging.getLogger(__name__)

# the same bit in groupdq and in a rate product's dq; stcal's DQ compression carries only SATURATED, JUMP_DET and
# DO_NOT_USE from the groups into the rate products
CHARGELOSS = dqflags.group["CHARGELOSS"]


def _span(values, fmt):
    """The range of ``values`` as "low to high" in the format ``fmt``, or the one value when they all agree.

    Parameters
    ----------
    values : sequence of float
        Per-channel values.
    fmt : str
        Format spec for one value, such as ``'+.2f'``.

    Returns
    -------
    str
        ``f"{low:{fmt}} to {high:{fmt}}"`` or ``f"{value:{fmt}}"``.
    """
    low, high = min(values), max(values)
    if f"{low:{fmt}}" == f"{high:{fmt}}":
        return f"{low:{fmt}}"
    return f"{low:{fmt}} to {high:{fmt}}"


def log_new_jumps(new_jumps, input_jumps, rejection_threshold):
    """Log the pixels in which the fit's own jump search found jumps, apart from those the jump step had flagged.

    Parameters
    ----------
    new_jumps : ndarray of int, shape (nints, nrows, ncols)
        Per pixel and integration, the differences the likelihood jump
        search flagged on top of the input DQ (``integ_info["new_jumps"]``).
    input_jumps : ndarray of bool, shape (nints, nrows, ncols)
        Per pixel and integration, whether the input DQ has JUMP_DET in any
        group.
    rejection_threshold : float or None
        The search threshold in sigma; None is stcal's default of 4.5.

    Returns
    -------
    unflagged : int
        The pixels with a new jump that the jump step had not flagged,
        counted once per integration.
    flagged : int
        The pixels with a new jump that the jump step had flagged in other
        groups, counted once per integration.
    """
    new_jumps = np.asarray(new_jumps)
    input_jumps = np.asarray(input_jumps, dtype=bool)
    found = new_jumps > 0
    unflagged = int(np.count_nonzero(found & ~input_jumps))
    flagged = int(np.count_nonzero(found & input_jumps))
    nints = new_jumps.shape[0]
    over = f" over the {nints} integrations" if nints > 1 else ""
    log.info(
        f"The fit's jump search found jumps in {unflagged} pixel{'s' if unflagged != 1 else ''} the jump step had "
        f"not flagged ({100 * unflagged / new_jumps.size:.2g} percent){over}, and more groups to exclude in "
        f"{flagged} pixel{'s' if flagged != 1 else ''} it had flagged"
    )
    threshold = 4.5 if rejection_threshold is None else rejection_threshold
    log.debug(
        f"Likelihood jump search at {threshold:g} sigma: {int(new_jumps.sum())} differences flagged in "
        f"{unflagged + flagged} pixel-integrations, {int(np.count_nonzero(new_jumps > 1))} of them with more than one"
    )
    return unflagged, flagged


class ResetRampFitStep(Step):
    """Fit ramps by maximum likelihood with a Gaussian prior on the reset level.

    Input is a `~stdatamodels.jwst.datamodels.RampModel` after the jump step
    (and after `StreamCleanStep` with ``clean_first_group`` when both are
    used).  Output is an `~stdatamodels.jwst.datamodels.ImageModel` and a
    `~stdatamodels.jwst.datamodels.CubeModel` as from the jwst ramp_fit step.
    ``meta.cal_step.ramp_fit`` is set to COMPLETE as well so that downstream
    steps treat the result as a rate product.

    The prior on the reset level comes from a calibration ASDF file written
    by ``snowblind-reset-calib`` (``reset_calib``), or from a scalar
    ``sigma_b``.  Main options: ``use_pedestal_mean`` takes the mean reset
    level map from the file; ``t1_scale`` and ``per_channel_timing`` set the
    first-read timing; ``anchor_offset_to_sky`` measures the reset offset
    per output channel in each integration and ``anchor_timing_to_stars``
    the first-read scale per output channel, from the exposure itself;
    ``save_opt`` writes the
    ``used_reset`` and ``d0_resid`` diagnostics.  Fewer than ``MIN_NGROUPS``
    (2) groups gives no rate products, as in the jwst step.
    """

    class_alias = "reset_rampfit"
    fits_keyword = "S_RSTRMP"
    fits_comment = "Reset ramp fit: snowblind.ResetRampFitStep"

    spec = """
        reset_calib = string(default=None)  # ASDF from snowblind-reset-calib; without it and without sigma_b, the calibration packaged for the detector is used
        sigma_b = float(default=None)  # DN; scalar reset scatter, overrides the calibration file
        t1_scale = float(default=None)  # fraction of the nominal first interval the first read integrates, for this exposure; overrides the file and its rescaling
        per_channel_timing = boolean(default=True)  # use the file's per-channel t1_scale and reset_offset when present
        use_pedestal_mean = boolean(default=False)  # prior mean of the reset level from the calibration file's pedestal_mean map
        prior_highpass = boolean(default=True)  # remove the pedestal map's row, even-odd and column structure, as stream_clean removes it from the first read
        reset_offset = float(default=0.0)  # DN added to the prior mean of the reset level, on top of the file's or the anchored value
        anchor_offset_to_sky = boolean(default=True)  # measure the reset offset per channel in each integration from its own faint pixels instead of using the file's
        anchor_max_signal = float(default=50.0)  # DN; pixels whose first-resultant signal is below this count as sky for the anchor
        anchor_min_pixels = integer(default=1000)  # a channel with fewer sky pixels than this in an integration takes the median of that integration's other channels; an integration where none has enough takes the median of the other integrations, or the file's offsets when no integration has
        anchor_timing_to_stars = boolean(default=False)  # also fit the first-read scale per channel from this exposure's bright unsaturated pixels (needs many bright pixels)
        anchor_min_bright = integer(default=500)  # fewer bright pixels than this in a channel keeps the file's first-read scale there
        use_zeroframe = boolean(default=True)  # use the zeroframe when present
        rejection_threshold = float(default=None)  # sigma threshold of the likelihood jump search, which runs on top of the jump step's flags; None for stcal's 4.5
        save_opt = boolean(default=False)  # save used_reset and d0_resid as a _resetfit ASDF product
        # accepted so that the step fits the ramp_fit slot of calwebb_detector1, whose CRDS parameters set them; not used
        algorithm = string(default='LIKELY')  # the fit is always the reset-anchored likelihood fit
        int_name = string(default='')
        opt_name = string(default='')
        suppress_one_group = boolean(default=False)  # one-group pixels are what the reset point is for; never suppressed
        firstgroup = integer(default=None)  # not implemented; a value given is reported and ignored
        lastgroup = integer(default=None)  # not implemented; a value given is reported and ignored
        maximum_cores = string(default='1')  # the fit runs in one process
        as_hook = boolean(default=False)  # return the rate image alone, as a post-hook of a skipped ramp_fit must, and write the rateints product
        skip = boolean(default=False)
    """  # noqa: E501

    reference_file_types = ["readnoise", "gain", "superbias"]

    def process(self, step_input):
        """Fit the ramps of a group-level product.

        Parameters
        ----------
        step_input : str or `~stdatamodels.jwst.datamodels.RampModel`
            A ``_jump`` ramp or its path; data shape
            (nints, ngroups, nrows, ncols) in DN.

        Returns
        -------
        out_model : `~stdatamodels.jwst.datamodels.ImageModel` or None
            The rate product in DN/s, averaged over integrations.  With
            ``save_results`` the two products are written with the
            ``_rate`` and ``_rateints`` suffixes.  With ``as_hook`` only
            this model is returned and the ``_rateints`` product is written.
        int_model : `~stdatamodels.jwst.datamodels.CubeModel` or None
            The per-integration rate product in DN/s.  Both are None when
            the ramp has fewer than ``MIN_NGROUPS`` (2) groups.
        """
        result = self.prepare_output(step_input, open_as_type=datamodels.RampModel)

        ngroups = result.data.shape[1]
        if ngroups < MIN_NGROUPS:
            # Like the jwst ramp_fit step when no fit is possible: no rate products.
            log.warning(f"ngroups = {ngroups} is below the minimum of {MIN_NGROUPS}; no fit done")
            return None, None
        nframes = int(result.meta.exposure.nframes or 1)
        if not searches_jumps(ngroups, nframes):
            if ngroups == 2:
                # the jwst jump step skips ramps of two groups
                log.warning("Two groups are too few for any jump search: neither the jump step nor this fit flags jumps")
            else:
                log.warning(
                    f"{ngroups} groups of {nframes} reads are too few for the fit's own jump search; "
                    "only the jump step's flags are used"
                )

        subtracted = superbias_basename(result.meta.ref_file.superbias.name)
        try:
            best = superbias_basename(self.get_reference_file(result, "superbias"))
        except Exception as error:  # no CRDS match (synthetic data, no date): the check is informational only
            log.debug(f"No best superbias reference for this data: {error}")
            best = None
        if subtracted is not None and best is not None and subtracted != best:
            log.warning(
                f"The data had superbias {subtracted} subtracted; the current best reference is {best}. "
                "The prior is corrected for the file that was subtracted."
            )
        sigma_b, t1_scale, reset_level, channel_timing = self._reset_prior(result)

        readnoise_filename = self.get_reference_file(result, "readnoise")
        gain_filename = self.get_reference_file(result, "gain")
        log.info(f"Using READNOISE reference file: {readnoise_filename}")
        log.info(f"Using GAIN reference file: {gain_filename}")
        with (
            datamodels.ReadnoiseModel(readnoise_filename) as readnoise_model,
            datamodels.GainModel(gain_filename) as gain_model,
        ):
            if gain_model.meta.exposure.gain_factor is not None:
                result.meta.exposure.gain_factor = gain_model.meta.exposure.gain_factor
            readnoise_2d, gain_2d = get_reference_file_subarrays(result, readnoise_model, gain_model)

        ramp_data = create_ramp_fit_class(result, "LIKELY", dqflags.pixel, suppress_one_group=False)
        ramp_data.rejection_threshold = self.rejection_threshold
        if not self.use_zeroframe:
            ramp_data.zeroframe = None

        if self.firstgroup is not None or self.lastgroup is not None:
            log.warning("firstgroup and lastgroup are accepted for the ramp_fit slot but not implemented; all groups are fitted")
        log.info(
            f"Reset-anchored likelihood fit: the reset level enters as an extra resultant with a scatter of "
            f"{float(np.nanmedian(sigma_b)):.3g} DN, and the first read weighs {t1_scale:.3f} of its nominal time"
        )
        log.debug(
            f"sigma_b {'per pixel, median ' if np.ndim(sigma_b) == 2 else ''}{float(np.nanmedian(sigma_b)):.3g} DN, "
            f"t1_scale {t1_scale:.4f}, reset level median {float(np.nanmedian(reset_level)):.2f} DN"
            + (f", per channel t1_scale {channel_timing[0]} offsets {channel_timing[1]}" if channel_timing else "")
        )
        blocks = readout.channel_blocks(result.data.shape[-2:], result.meta.subarray.fastaxis, result.meta.subarray.slowaxis)
        nints = result.data.shape[0]
        anchored = self.anchor_offset_to_sky
        # the prior without any scalar offset: the map (or zero); the offsets below are whole on top of it
        base = np.asarray(reset_level, dtype=np.float32) - np.float32(self._scalar_offset)
        if anchored:
            t1_scales = channel_timing[0] if channel_timing else [t1_scale] * len(blocks)
            # the file's absolute offsets per channel (channel_timing holds them relative to the file's scalar offset)
            file_scalar = self._scalar_offset - self.reset_offset
            file_offsets = [o + file_scalar for o in channel_timing[1]] if channel_timing else [file_scalar] * len(blocks)
            if self.anchor_timing_to_stars:
                fitted = star_anchored_scales(
                    result, base, blocks, self.use_zeroframe, self.anchor_min_bright, fallback=list(t1_scales),
                )
                log.info(
                    f"First-read timing anchored to this exposure's bright pixels: {_span(fitted, '.3f')} of the nominal "
                    f"time across the channels (calibration {_span(t1_scales, '.3f')})"
                )
                log.debug(
                    "First-read scales per channel: " + ", ".join(f"{k:.4f}" for k in fitted)
                    + " (calibration file, carried to this pattern: " + ", ".join(f"{k:.4f}" for k in t1_scales) + ")"
                )
                t1_scales = [float(k) for k in fitted]
            table = _sky_offsets_per_integration(
                result, base, t1_scales, blocks, self.use_zeroframe, self.anchor_max_signal, self.anchor_min_pixels,
                file_offsets,
            )
            log.info(
                f"Reset level anchored to each integration's sky pixels: offsets of {_span(table.ravel().tolist(), '+.2f')} "
                f"DN across {nints} integration{'s' if nints != 1 else ''} and the channels, against "
                f"{_span(file_offsets, '+.2f')} in the calibration"
            )
            for integration, row in enumerate(table):
                values = ", ".join(f"{b:+.2f}" for b in row)
                log.debug(f"Integration {integration + 1} reset offsets per channel: {values} DN")
            # the offset of the reset level over the prior (the pedestal map, or zero), per integration and channel
            offsets = table + self.reset_offset
        elif channel_timing:
            t1_scales = channel_timing[0]
            offsets = np.tile([self._scalar_offset + offset for offset in channel_timing[1]], (nints, 1))
        else:
            t1_scales = None
            offsets = np.full((nints, 1), self._scalar_offset)
        if t1_scales is not None:
            image_info, integ_info, _ = likely_ramp_fit_reset_blocks(
                ramp_data, readnoise_2d, gain_2d, sigma_b, blocks, t1_scales, [base] * len(blocks),
                use_zeroframe=self.use_zeroframe, integration_offsets=offsets,
            )
        else:
            image_info, integ_info, _ = likely_ramp_fit_reset(
                ramp_data,
                readnoise_2d,
                gain_2d,
                sigma_b,
                t1_scale=t1_scale,
                use_zeroframe=self.use_zeroframe,
                reset_level=reset_level,
            )
        input_jumps = np.any((ramp_data.groupdq & ramp_data.flags_jump_det) > 0, axis=1)
        log_new_jumps(integ_info["new_jumps"], input_jumps, self.rejection_threshold)

        if self.save_opt:
            path = self.make_output_path(basepath=result.meta.filename, suffix="resetfit", ext="asdf")
            write_resetfit(
                path, integ_info, sigma_b, t1_scale, result.meta.instrument.detector, base,
                t1_scales=t1_scales, reset_offsets=offsets,
            )
            log.info(f"Saved reset diagnostics to {path}")

        fit_record = {
            "unit": "DN",
            "reset_level_scatter": float(np.nanmedian(sigma_b)),
            "reset_offset": [[float(offset) for offset in row] for row in offsets],
            "reset_offset_origin": "sky" if anchored else "prior",
            "first_read_time_scale": [float(k) for k in (t1_scales if t1_scales is not None else [t1_scale])],
            "first_read_time_origin": "stars" if anchored and self.anchor_timing_to_stars else "prior",
        }

        out_model = create_image_model(result, image_info)
        _take_records(result, out_model)
        self.record(out_model, **fit_record)
        out_model.meta.bunit_data = "DN/s"
        out_model.meta.bunit_err = "DN/s"
        out_model.meta.cal_step.ramp_fit = "COMPLETE"
        self.set_cal_step(out_model, "COMPLETE")

        int_times_stripe = getattr(result, "int_times_stripe", None)
        if int_times_stripe is not None and len(int_times_stripe) == 0:
            int_times_stripe = None
        int_model = create_integration_model(result, integ_info, result.int_times, int_times_stripe)
        _take_records(result, int_model)
        self.record(int_model, **fit_record)
        int_model.meta.bunit_data = "DN/s"
        int_model.meta.bunit_err = "DN/s"
        int_model.meta.cal_step.ramp_fit = "COMPLETE"
        self.set_cal_step(int_model, "COMPLETE")
        _carry_chargeloss(result.groupdq, out_model, int_model)
        # match how jwst's ramp fit works; set NaN at DO_NOT_USE pixels
        match_nans_and_flags(out_model)
        match_nans_and_flags(int_model)

        # the pipeline's product names, from the exposure's file name (inside a hook stpipe has no other name
        # to go by); left to stpipe, a two-model result would get indexed names
        basename = result.meta.filename
        if self.as_hook:
            # a hook's return value becomes the pipeline's data, which must be one model; the pipeline writes
            # the rate, so the rateints product is written here or not at all
            self.save_model(int_model, suffix="rateints", output_file=basename, force=True)
            self.save_results = False
        elif self.save_results:
            self.save_model(out_model, suffix="rate", output_file=basename, force=True)
            self.save_model(int_model, suffix="rateints", output_file=basename, force=True)
            self.save_results = False

        if result is not step_input:
            del result
        if self.as_hook:
            return out_model
        return out_model, int_model

    def _reset_prior(self, model):
        """Return ``(sigma_b, t1_scale, reset_level, channel_timing)`` from the parameters and the calibration file.

        ``channel_timing`` is ``(t1_scales, reset_offsets)`` per channel when
        the file carries them and ``per_channel_timing`` is set and no
        ``t1_scale`` override was given; otherwise None.  The step's
        ``reset_offset`` is added on top of the file's offsets.

        Parameters
        ----------
        model : `~stdatamodels.jwst.datamodels.RampModel`
            The ramp being fitted; supplies the detector name, image shape,
            readout axes, subtracted superbias and first-group time.

        Returns
        -------
        sigma_b : float or ndarray of float64, shape (nrows, ncols)
            Reset-level scatter in DN.
        t1_scale : float
            First-read scale, carried to this exposure's first-group time
            when the file records ``t1_seconds``.
        reset_level : float32 or ndarray of float32, shape (nrows, ncols)
            Prior mean of the reset level in DN.
        channel_timing : tuple or None
            ``(t1_scales, reset_offsets)`` lists per channel, or None.
        """
        t1_scale = self.t1_scale
        sigma_b = self.sigma_b
        reset_level = np.float32(self.reset_offset)
        channel_timing = None
        if self.use_pedestal_mean and self.reset_calib is None:
            raise ValueError("use_pedestal_mean needs reset_calib")
        tree = None
        if self.reset_calib is not None:
            tree = read_calibration(self.reset_calib)
        elif sigma_b is None:
            tree = default_calibration(model.meta.instrument.detector)
            provenance = tree.get("provenance") or {}
            files = provenance.get("input_files", [])
            log.info(
                f"Using the reset calibration packaged for {tree['detector']}, measured "
                f"{str(provenance.get('date', ''))[:10]} from {len(files)} dark exposure{'s' if len(files) != 1 else ''}"
            )
            log.debug(
                f"Packaged calibration: sigma_b {tree['sigma_b_median']:.2f} DN, t1_scale {tree['t1_scale']:.4f}, "
                f"from {', '.join(files)}"
            )
        if tree is not None:
            file_offset = float(tree.get("reset_offset", 0.0) or 0.0)
            reset_level = np.float32(self.reset_offset + file_offset)
            scales = tree.get("t1_scale_channels")
            offsets = tree.get("reset_offset_channels")
            if self.per_channel_timing and (scales is not None or offsets is not None):
                nchannels = len(scales) if scales is not None else len(offsets)
                offsets = offsets if offsets is not None else [file_offset] * nchannels
                if self.t1_scale is None and scales is not None:
                    channel_scales = [float(v) for v in scales]
                else:
                    # a t1_scale override (or a file without per-channel scales) applies to every channel
                    one_scale = self.t1_scale if self.t1_scale is not None else tree.get("t1_scale", 1.0)
                    channel_scales = [float(one_scale)] * nchannels
                # the per-channel offsets replace the file's scalar offset; the step's offset stays on top
                channel_timing = (channel_scales, [float(v) - file_offset for v in offsets])
            if self.use_pedestal_mean:
                mean = calibrated_pedestal_map(
                    tree,
                    model.data.shape[-2:],
                    model.meta.subarray.fastaxis,
                    model.meta.subarray.slowaxis,
                    highpass=self.prior_highpass,
                    science_superbias=model.meta.ref_file.superbias.name,
                )
                reset_level = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32) + reset_level
            detector = str(tree.get("detector", "")).upper()
            if detector and detector != str(model.meta.instrument.detector).upper():
                raise ValueError(
                    f"Calibration file is for {detector}, data are {model.meta.instrument.detector}"
                )
            scale_from_file = t1_scale is None
            if t1_scale is None:
                t1_scale = float(tree.get("t1_scale", 1.0))
            t1_data = first_group_time(model)
            t1_cal = tree.get("t1_seconds")
            if t1_cal is not None and t1_data > 0 and scale_from_file:
                # a t1_scale given to the step is for this exposure's first-group time and is used as it is
                # the shortfall is a delay in seconds; carry it to this exposure's first-group time
                t1_scale = rescale_t1(t1_scale, float(t1_cal), t1_data)
                if channel_timing is not None:
                    channel_timing = ([rescale_t1(k, float(t1_cal), t1_data) for k in channel_timing[0]], channel_timing[1])
                log.info(
                    f"First-read timing carried from the calibration's first-group time of {float(t1_cal):.2f} s to this "
                    f"exposure's {t1_data:.2f} s"
                )
                log.debug(f"t1_scale after the carry: {t1_scale:.4f}")
            elif t1_cal is None and tree.get("t1_scale") is not None and abs(float(tree.get("t1_scale", 1.0)) - 1.0) > 1e-6:
                log.warning(
                    "The calibration's t1_scale has no first-group time recorded; it is used as it is, which is only right "
                    "for exposures with the readout pattern it was measured on"
                )
            if sigma_b is None:
                sigma_b = float(tree["sigma_b_median"])
        if sigma_b is None:
            raise ValueError("reset_rampfit needs either reset_calib or sigma_b")
        if np.ndim(sigma_b) == 0 and not (np.isfinite(sigma_b) and sigma_b > 0):
            raise ValueError(f"sigma_b must be positive and finite, got {sigma_b}")
        if t1_scale is None:
            t1_scale = 1.0
        self._scalar_offset = float(reset_level) if np.ndim(reset_level) == 0 else float(self.reset_offset + file_offset)
        return sigma_b, float(t1_scale), reset_level, channel_timing


def _carry_chargeloss(groupdq, rate, rateints):
    """Set CHARGELOSS in the rate and rateints DQ of each pixel that has it in a group of the integration.

    `snowblind.saturation.flag_saturation_neighbors` sets it on the pixels next to
    saturated ones, which persist after the reset as the saturated pixels do.

    Parameters
    ----------
    groupdq : ndarray, shape (nints, ngroups, nrows, ncols)
        The ramp's group DQ.
    rate : `~stdatamodels.jwst.datamodels.ImageModel`
        The rate product, updated in place.
    rateints : `~stdatamodels.jwst.datamodels.CubeModel`
        The rateints product, updated in place.
    """
    for integration, groups in enumerate(groupdq):
        flagged = np.any(groups & CHARGELOSS, axis=0)
        rateints.dq[integration][flagged] |= CHARGELOSS
        rate.dq[flagged] |= CHARGELOSS


def _take_records(ramp, product):
    """Copy to a rate product the records of the ramp that the jwst helpers leave out.

    The jwst ``create_image_model`` and ``create_integration_model`` copy the
    metadata with ``update``, which takes only what has a FITS keyword in the schema:
    it leaves out the ``meta.cal_step`` entries of steps outside jwst,
    ``meta.snowblind``, the history and the primary header cards kept in
    ``extra_fits``.  This copies those that ``product`` lacks, all but the
    NEXTEND card, which counts the extensions of the ramp's file.

    Parameters
    ----------
    ramp : `~stdatamodels.jwst.datamodels.RampModel`
        The ramp the product is made from.
    product : DataModel
        The rate or rateints model, updated in place.
    """
    for key, value in ramp.meta.cal_step.instance.items():
        if key not in product.meta.cal_step.instance:
            setattr(product.meta.cal_step, key, value)
    if "snowblind" in ramp.meta.instance:
        blocks = product.meta.instance.setdefault("snowblind", {})
        for alias, block in ramp.meta.instance["snowblind"].items():
            blocks.setdefault(alias, copy.deepcopy(block))
    present = _history(product)
    for description in _history(ramp):
        if description not in present:
            product.add_history_entry(description)
    header = product._instance.setdefault("extra_fits", {}).setdefault("PRIMARY", {}).setdefault("header", [])
    keywords = {card[0] for card in header}
    for card in ramp._instance.get("extra_fits", {}).get("PRIMARY", {}).get("header", []):
        if card[0] not in keywords and card[0] != "NEXTEND":
            header.append(list(card))


def calibrated_pedestal_map(tree, shape, fastaxis, slowaxis, highpass=True, science_superbias=None):
    """The calibration's pedestal map for a science exposure, high-passed by default.

    The map is the mean reset level of the darks after their superbias was
    subtracted.  A superbias reference tracks the reset level of its epoch
    (two NRCALONG references from 2022 and 2025 differ by 11700 DN), so the
    residual relative to each epoch's own superbias is the quantity that
    transfers between epochs, and the map is used as it is for an exposure
    processed with a different superbias.  The step says so, because the
    per-pixel part of the residual has not been checked across epochs.

    Parameters
    ----------
    tree : dict
        Calibration tree from `~snowblind.reset_calib.read_calibration`;
        ``pedestal_mean`` and ``provenance["superbias"]`` are used.
    shape : tuple of int
        ``(nrows, ncols)`` of the data; the map must match it.
    fastaxis : int
        ``meta.subarray.fastaxis`` of the data, for the high-pass.
    slowaxis : int
        ``meta.subarray.slowaxis`` of the data.
    highpass : bool
        Apply `highpass_prior` to the map.
    science_superbias : str or None
        Name of the superbias subtracted from the data, compared with the
        calibration's to decide whether to warn.

    Returns
    -------
    ndarray of float32, shape (nrows, ncols)
        The pedestal map in DN, NaN where the calibration has no value.
    """
    mean = np.array(tree["pedestal_mean"], dtype=np.float32)
    if mean.shape != tuple(shape):
        raise ValueError(f"pedestal_mean shape {mean.shape} does not match data {tuple(shape)}")
    cal = superbias_basename(tree.get("provenance", {}).get("superbias"))
    sci = superbias_basename(science_superbias)
    if cal is None:
        log.warning("The calibration file does not record its superbias; the prior cannot be checked against the data's")
    elif sci is not None and cal != sci:
        log.warning(
            f"The data had superbias {sci} subtracted, the calibration darks {cal}: the pedestal map is used as "
            "the residual against the data's own epoch; its per-pixel part is untested across epochs"
        )
    if highpass:
        mean = highpass_prior(mean, fastaxis, slowaxis)
    return mean


def reset_prior_map(
    calib_path, shape, fastaxis, slowaxis, highpass=True, per_channel_timing=True, reset_offset=0.0, science_superbias=None
):
    """The per-pixel prior mean of the reset level, DN: pedestal map (high-passed by default) plus the offsets.

    This is the reference that ``stream_clean`` cleans the first read
    against and that ``reset_rampfit`` anchors to, built in one place so
    the two agree.  ``science_superbias`` is the name of the superbias
    subtracted from the data; when it differs from the calibration's the
    map is corrected by the difference of the two reference images.

    Parameters
    ----------
    calib_path : str
        Calibration ASDF file from ``snowblind-reset-calib``.
    shape : tuple of int
        ``(nrows, ncols)`` of the data.
    fastaxis : int
        ``meta.subarray.fastaxis`` of the data.
    slowaxis : int
        ``meta.subarray.slowaxis`` of the data.
    highpass : bool
        Apply `highpass_prior` to the pedestal map.
    per_channel_timing : bool
        Add the file's ``reset_offset_channels`` per output channel when it
        has them; otherwise the scalar ``reset_offset`` is added everywhere.
    reset_offset : float
        Extra offset in DN added on top of the file's.
    science_superbias : str or None
        Name of the superbias subtracted from the data, passed to
        `calibrated_pedestal_map`.

    Returns
    -------
    ndarray of float32, shape (nrows, ncols)
        Prior mean of the reset level in DN; zero where the map has no
        value, plus the offsets.
    """
    tree = read_calibration(calib_path)
    mean = calibrated_pedestal_map(tree, shape, fastaxis, slowaxis, highpass=highpass, science_superbias=science_superbias)
    level = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32) + np.float32(reset_offset)
    file_offset = float(tree.get("reset_offset", 0.0) or 0.0)
    scales = tree.get("t1_scale_channels")
    offsets = tree.get("reset_offset_channels")
    if per_channel_timing and scales is not None:
        offsets = offsets if offsets is not None else [file_offset] * len(scales)
        for (rows, cols), offset in zip(readout.channel_blocks(tuple(shape), fastaxis, slowaxis), offsets):
            level[rows, cols] += np.float32(offset)
    else:
        level += np.float32(file_offset)
    return level


def _first_resultant(model, use_zeroframe, integration=0):
    """The first resultant of one integration, its time since reset, a usable mask, the later-group slope (DN/s) and t1.

    Parameters
    ----------
    model : `~stdatamodels.jwst.datamodels.RampModel`
        The ramp; ``data``, ``groupdq``, ``pixeldq``, ``zeroframe`` and the
        exposure timing keywords are read.
    use_zeroframe : bool
        Take the zeroframe as the first resultant when the model has one
        with any non-zero pixel in this integration; otherwise group 0 is used.
    integration : int
        Index of the integration read.

    Returns
    -------
    first : ndarray of float64, shape (nrows, ncols)
        The first resultant in DN (zeroframe or group 0).
    t_first : float
        Its time since reset in seconds: the frame time for the zeroframe,
        else the first group's mean time.
    clean : ndarray of bool, shape (nrows, ncols)
        Pixels with no group flag, no DO_NOT_USE pixel flag, a usable
        first resultant and finite values.
    rest : ndarray of float64, shape (nrows, ncols)
        Slope of groups 1 onwards in DN/s, or of both groups of a two-group
        ramp.
    t1 : float
        Mean time since reset of the first group in seconds.
    """
    from .stream_clean import slope_per_group

    exposure = model.meta.exposure
    t1 = first_group_time(model)
    data = model.data[integration]
    groupdq = np.asarray(model.groupdq[integration])
    zeroframe = getattr(model, "zeroframe", None)
    if use_zeroframe and zeroframe is not None and np.any(zeroframe[integration] != 0):
        first = np.asarray(zeroframe[integration], dtype=np.float64)
        t_first = float(exposure.frame_time)
        usable = first != 0
    else:
        first = np.asarray(data[0], dtype=np.float64)
        t_first = t1
        usable = np.ones(first.shape, dtype=bool)
    # groups 1 onwards hold no difference of their own on a two-group ramp
    later = slice(1, None) if data.shape[0] > 2 else slice(None)
    rest = slope_per_group(data[later], groupdq[later]) / float(exposure.group_time)
    clean = np.all(groupdq == 0, axis=0) & ((model.pixeldq & dqflags.pixel["DO_NOT_USE"]) == 0) & usable
    clean &= np.isfinite(rest) & np.isfinite(first)
    return first, t_first, clean, rest, t1


def star_anchored_scales(model, base_level, blocks, use_zeroframe, min_bright=500, fallback=None,
                         bright_range=(50.0, 2000.0), nbins=6, min_per_bin=20, resultant=None):
    """The first-read scale per channel from the exposure's own bright, unsaturated pixels.

    With ``y = first - prior - a * t_first`` (the first resultant's residual
    against nominal timing) and ``x = a`` the slope of the later groups,
    ``y = b - (1 - k) * t1 * x``: the slope of ``y`` against ``x`` over
    pixels whose nominal first-resultant signal lies in ``bright_range`` DN
    gives ``k``, from the medians of ``y`` in logarithmic bins of ``x``.  The
    scale measured on one readout pattern has not carried to others (0.90
    on BRIGHT1, 0.92 on SHALLOW4, 1.01 on MEDIUM8), and a scale wrong by
    0.04 biases the rate of every pixel the reset point weighs on by about
    a percent.  Channels with fewer than ``min_bright`` such pixels, or whose
    fit leaves fewer than 3 bins, keep their ``fallback`` scale.

    Parameters
    ----------
    model : `~stdatamodels.jwst.datamodels.RampModel`
        The ramp, read through `_first_resultant`.
    base_level : float or ndarray, shape (nrows, ncols)
        Prior mean of the reset level in DN, subtracted from the first
        resultant.
    blocks : sequence of (slice, slice)
        Science-frame ``(rows, cols)`` of each output channel.
    use_zeroframe : bool
        Passed to `_first_resultant`.
    resultant : tuple or None
        The output of `_first_resultant` for ``model``, when the caller has it
        already; None computes it here.
    min_bright : int
        Fewer bright pixels than this in a channel keeps its fallback scale.
    fallback : sequence of float or None
        Scale per channel to keep when the fit is not possible; None means
        1.0 everywhere.
    bright_range : tuple of float
        ``(low, high)`` in DN of the nominal first-resultant signal for a
        pixel to count as bright.
    nbins : int
        Number of logarithmic bins of the slope between the ends of
        ``bright_range``.
    min_per_bin : int
        Bins with fewer pixels are left out of the line fit.

    Returns
    -------
    list of float
        First-read scale per channel, each fitted value clipped to
        ``[0.7, 1.1]``.
    """
    first, t_first, clean, rest, t1 = resultant if resultant is not None else _first_resultant(model, use_zeroframe)
    base = np.broadcast_to(np.asarray(base_level, dtype=np.float64), first.shape)
    nominal = rest * t_first
    scales = []
    fallback = [1.0] * len(blocks) if fallback is None else list(fallback)
    lo, hi = bright_range
    for (rows, cols), kept in zip(blocks, fallback):
        x = rest[rows, cols]
        y = first[rows, cols] - base[rows, cols] - nominal[rows, cols]
        bright = clean[rows, cols] & (nominal[rows, cols] > lo) & (nominal[rows, cols] < hi)
        if bright.sum() < min_bright:
            log.warning(f"Only {int(bright.sum())} bright pixels in a channel; its first-read scale stays at {kept:.4f}")
            scales.append(float(kept))
            continue
        edges = np.geomspace(lo, hi, nbins + 1) / t_first
        xs, ys, ws = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            sel = bright & (x >= a) & (x < b)
            if sel.sum() >= min_per_bin:
                xs.append(np.median(x[sel]))
                ys.append(np.median(y[sel]))
                ws.append(sel.sum())
        if len(xs) < 3:
            log.warning("Too few bright bins in a channel; its first-read scale stays at the file's")
            scales.append(float(kept))
            continue
        slope, _intercept = np.polyfit(np.array(xs), np.array(ys), 1, w=np.sqrt(np.array(ws, dtype=float)))
        k = 1.0 + slope / t1
        scales.append(float(np.clip(k, 0.7, 1.1)))
    return scales


def sky_anchored_offsets(
    model, base_level, t1_scales, blocks, use_zeroframe, max_signal=50.0, min_pixels=1000, resultant=None
):
    """The reset offset per channel of one integration from its own sky pixels, in DN.

    For each channel, the median over faint, unflagged pixels of the first
    resultant (the zeroframe when it is used, else group 0) minus the prior
    map minus the signal expected there from the slope of the later groups:
    ``a * (t_first - (1 - k) * t1)``, with ``k`` the channel's first-read
    scale.  The reset level drifts by 10 DN and more between epochs with the
    same superbias, and by as much between the integrations of one
    exposure, so a calibration constant cannot serve; a few DN is a few
    percent of the first read on a faint sky.  Channels with fewer than
    ``min_pixels`` sky pixels get NaN.

    Parameters
    ----------
    model : `~stdatamodels.jwst.datamodels.RampModel`
        The ramp, read through `_first_resultant`.
    base_level : float or ndarray, shape (nrows, ncols)
        Prior mean of the reset level in DN without any scalar offset.
    t1_scales : sequence of float
        First-read scale ``k`` per channel.
    blocks : sequence of (slice, slice)
        Science-frame ``(rows, cols)`` of each output channel.
    use_zeroframe : bool
        Passed to `_first_resultant`.
    max_signal : float
        Pixels whose expected first-resultant signal is below this (and
        above ``-0.4 * max_signal``), in DN, count as sky.
    min_pixels : int
        A channel with fewer sky pixels than this gets NaN.
    resultant : tuple or None
        The output of `_first_resultant` for the integration, when the
        caller has it already; None computes it here for the first
        integration.

    Returns
    -------
    list of float
        Reset offset per channel in DN, NaN where there are too few sky pixels.
    """
    first, t_first, clean, rest, t1 = resultant if resultant is not None else _first_resultant(model, use_zeroframe)
    base = np.broadcast_to(np.asarray(base_level, dtype=np.float64), first.shape)
    offsets = []
    for (rows, cols), k in zip(blocks, t1_scales):
        signal = rest[rows, cols] * (t_first - (1.0 - float(k)) * t1)
        faint = clean[rows, cols] & (signal < max_signal) & (signal > -0.4 * max_signal)
        if faint.sum() < min_pixels:
            offsets.append(float("nan"))
            continue
        residual = first[rows, cols] - base[rows, cols] - signal
        offsets.append(float(np.median(residual[faint])))
    return offsets


def _sky_offsets_per_integration(
    model, base_level, t1_scales, blocks, use_zeroframe, max_signal, min_pixels, file_offsets
):
    """The reset offset of each integration and channel from the exposure's own sky pixels, in DN.

    `sky_anchored_offsets` on each integration in turn.  A channel with too
    few sky pixels in an integration takes the median of that integration's
    other channels, which mostly move with it; an integration in which no
    channel has enough takes the median offsets of the integrations that
    have, which lie closer than a calibration from another epoch, and
    ``file_offsets`` serve only when no integration has enough.  One warning
    sums up each case.

    Parameters
    ----------
    model : `~stdatamodels.jwst.datamodels.RampModel`
        The ramp, read one integration at a time through `_first_resultant`.
    base_level : float or ndarray, shape (nrows, ncols)
        Prior mean of the reset level in DN without any scalar offset.
    t1_scales : sequence of float
        First-read scale per channel.
    blocks : sequence of (slice, slice)
        Science-frame ``(rows, cols)`` of each output channel.
    use_zeroframe : bool
        Passed to `_first_resultant`.
    max_signal : float
        Passed to `sky_anchored_offsets`.
    min_pixels : int
        Passed to `sky_anchored_offsets`.
    file_offsets : sequence of float
        Offset per channel in DN when no integration has a channel with
        enough sky pixels.

    Returns
    -------
    ndarray of float64, shape (nints, nchannels)
        Reset offset per integration and channel in DN.
    """
    nints = model.data.shape[0]
    table = np.empty((nints, len(blocks)), dtype=np.float64)
    from_other_channels = []
    for integration in range(nints):
        resultant = _first_resultant(model, use_zeroframe, integration)
        row = np.array(sky_anchored_offsets(
            model, base_level, t1_scales, blocks, use_zeroframe, max_signal, min_pixels, resultant=resultant
        ))
        missing = ~np.isfinite(row)
        if missing.any() and not missing.all():
            row[missing] = np.median(row[~missing])
            from_other_channels.append(integration + 1)
        table[integration] = row
    if from_other_channels:
        log.warning(
            f"Fewer than {min_pixels} sky pixels in some channels of {len(from_other_channels)} of {nints} integrations; "
            "those channels take the median offset of the integration's other channels"
        )
        log.debug(f"Integrations with channels short of sky pixels: {from_other_channels}")
    without_sky = ~np.isfinite(table[:, 0])
    if without_sky.all():
        table[:] = np.asarray(file_offsets, dtype=np.float64)
        log.warning(f"No channel has {min_pixels} sky pixels in any integration; the calibration's reset offsets are used")
    elif without_sky.any():
        table[without_sky] = np.median(table[~without_sky], axis=0)
        log.warning(
            f"No channel has {min_pixels} sky pixels in {int(without_sky.sum())} of {nints} integrations; "
            "those integrations take the median offsets of the other integrations"
        )
        log.debug(f"Integrations without sky pixels: {(np.flatnonzero(without_sky) + 1).tolist()}")
    return table


def first_group_time(model):
    """Mean time since reset of the first group's reads, in seconds (the stcal convention).

    Parameters
    ----------
    model : `~stdatamodels.jwst.datamodels.RampModel`
        Supplies ``meta.exposure.frame_time`` and ``meta.exposure.nframes``.

    Returns
    -------
    float
        ``frame_time * (nframes + 1) / 2`` in seconds.
    """
    exposure = model.meta.exposure
    return float(exposure.frame_time) * (int(exposure.nframes) + 1) / 2.0


def rescale_t1(t1_scale, t1_calibration, t1_data):
    """Carry a first-read scale measured at one first-group time to another, as a fixed delay in seconds.

    Parameters
    ----------
    t1_scale : float
        First-read scale measured on the calibration exposure.
    t1_calibration : float
        First-group time of the calibration exposure in seconds.
    t1_data : float
        First-group time of the exposure being fitted in seconds.

    Returns
    -------
    float
        ``1 - (1 - t1_scale) * t1_calibration / t1_data``.
    """
    delay = (1.0 - float(t1_scale)) * float(t1_calibration)
    return 1.0 - delay / float(t1_data)


def highpass_prior(pedestal_mean, fastaxis, slowaxis):
    """Remove the slow structure of a pedestal map: per-channel row medians, even-odd and per-column offsets.

    The reset-anchored fit uses group 0 minus this map as a difference.
    When ``stream_clean`` cleans the first read (``clean_first_group``) it
    removes the read's row structure, which includes the real row pattern
    of the reset level; the map must lose the same structure or the fit
    inherits it with the opposite sign.  The row pattern of a calibrated
    map is about 3 DN rms on NRCA1 and repeats between darks, so it is
    not noise, but it is in both the first read and the map and cancels
    only if both are treated alike.  The per-channel mean of the map is
    kept, since the sky-anchored reset offsets are defined relative to it.

    Parameters
    ----------
    pedestal_mean : ndarray, shape (nrows, ncols)
        Pedestal map in the science frame, DN, NaN where unknown.
    fastaxis : int
        ``meta.subarray.fastaxis`` of the data.
    slowaxis : int
        ``meta.subarray.slowaxis`` of the data.

    Returns
    -------
    ndarray of float32, shape (nrows, ncols)
        The map minus its slow structure, DN; NaN where the input was.
    """
    from .stream_clean import estimate_noise

    finite = np.isfinite(pedestal_mean)
    image = np.where(finite, pedestal_mean, 0.0).astype(np.float32)
    slow = estimate_noise(
        image, finite.copy(), fastaxis, slowaxis, "row_median", even_odd_columns=True, column_offsets=True
    )
    blocks = readout.channel_blocks(image.shape, fastaxis, slowaxis)
    for rows, cols in blocks:
        inside = finite[rows, cols]
        if np.any(inside):
            slow[rows, cols] -= np.mean(slow[rows, cols][inside])
    return np.where(finite, image - slow, np.nan).astype(np.float32)


def write_resetfit(path, integ_info, sigma_b, t1_scale, detector, reset_level=0.0, t1_scales=None, reset_offsets=None):
    """Write the reset diagnostics of a fit to an ASDF file.

    Parameters
    ----------
    path : str
        Output ASDF file path.
    integ_info : dict
        Per-integration results of `likely_ramp_fit_reset`; the
        ``used_reset`` and ``d0_resid`` planes, shape
        (nints, nrows, ncols), are written along with their mean fraction
        and mean squared value.
    sigma_b : float or ndarray, shape (nrows, ncols)
        Reset-level scatter used by the fit, DN.
    t1_scale : float
        First-read scale used by the fit.
    detector : str
        Detector name.
    reset_level : float or ndarray, shape (nrows, ncols)
        Prior mean of the reset level used by the fit, DN, before any
        offset; its median plus the mean offset is stored as
        ``reset_level_median``.
    t1_scales : sequence of float or None
        First-read scale per output channel when the fit used them.
    reset_offsets : array_like of float, shape (nints, nchannels), or None
        Reset offset per integration and output channel in DN, added to
        ``reset_level``; stored as ``reset_offset_channels``.
    """
    used = np.asarray(integ_info["used_reset"])
    resid = np.asarray(integ_info["d0_resid"], dtype=np.float32)
    finite = np.isfinite(resid) & used
    tree = {
        "detector": detector,
        "sigma_b": np.asarray(sigma_b, dtype=np.float32),
        "t1_scale": float(t1_scale),
        "reset_level": np.asarray(reset_level, dtype=np.float32),
        "reset_level_median": float(np.nanmedian(reset_level))
        + (float(np.mean(reset_offsets)) if reset_offsets is not None else 0.0),
        "t1_scale_channels": None if t1_scales is None else [float(v) for v in t1_scales],
        "reset_offset_channels": (
            None if reset_offsets is None else [[float(v) for v in row] for row in np.atleast_2d(reset_offsets)]
        ),
        "used_reset": used,
        "d0_resid": resid,
        "used_reset_fraction": float(used.mean()),
        "d0_chisq": float(np.mean(resid[finite] ** 2)) if finite.any() else float("nan"),
    }
    with asdf.AsdfFile(tree) as handle:
        add_history(
            handle,
            f"Reset-anchored likelihood fit diagnostics for {detector}: sigma_b median "
            f"{float(np.nanmedian(sigma_b)):.2f} DN, t1_scale {float(t1_scale):.4f}",
        )
        handle.write_to(path)
