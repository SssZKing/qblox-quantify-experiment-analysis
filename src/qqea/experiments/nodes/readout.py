"""Readout nodes: IQ-blob threshold/rotation and readout frequency, amplitude,
duration and integration-weight optimization."""

import json
import os
import time
from typing import Iterable

import numpy as np
from quantify_core.analysis.readout_calibration_analysis import ReadoutCalibrationAnalysis
from quantify_scheduler.device_under_test.transmon_element import BasicTransmonElement

from qqea.experiments.nodes._base import NodeBase, batched_parameter, node
from qqea.experiments.runners import (
    readout_amp_optimization,
    readout_freq_optimization,
    readout_len_optimization,
    readout_weight_optimization,
)
from qqea.fitting.fits import (
    IQ_blob_SNR,
    RO_amp_fit,
    RO_freq_fit,
    RO_len_fit,
    all_zero_or_one,
    readout_excitation_select,
    readout_weight_extractor,
)
from qqea.fitting.readout import _discriminate_columns, _split_ge_shots
from qqea.schedules.single_qubit import (
    multiplexed_readout_calibration_sched,
    readout_calibration_sched,
    readout_excitation_sched,
)


def _average_fidelity(qoi):
    return (qoi['fid_est_0'] + qoi['fid_est_1']) / 2


def _threshold_and_rotation(qoi):
    """``(threshold, rotation in degrees mod 360)`` from a ReadoutCalibrationAnalysis."""
    threshold = qoi['acq_threshold'].nominal_value
    rotation = np.rad2deg(qoi['acq_rotation_rad'].nominal_value) % 360
    return threshold, rotation


class ReadoutNodes(NodeBase):

    @node
    def readout_calibration(self, qubit: BasicTransmonElement, num_points=6000,
                            fidelity_threshold=0.9, plot=False, update=True, relevel_pump=True):
        """Calibrate the readout threshold and rotation via an IQ-blob measurement.

        Prepares the qubit in |0> and |1> ``num_points`` times each, fits the two
        IQ blobs, and stores the optimal acquisition threshold and rotation on the
        qubit. Considered successful when the average of the two single-shot
        assignment fidelities exceeds ``fidelity_threshold``.

        Parameters
        ----------
        qubit : BasicTransmonElement
            The qubit object to calibrate.
        num_points : int, optional
            Number of single shots per prepared state (default 6000).
        fidelity_threshold : float, optional
            Minimum average assignment fidelity to accept (default 0.9).
        plot : bool, optional
            Whether to display the analysis figures (default False).
        update : bool, optional
            Whether to write the fitted threshold/rotation back to the qubit
            on success (default True).
        relevel_pump : bool, optional
            Re-send the TWPA pump power and check its error queue first
            (default True; needs ``twpa_pump`` on the instance, else skipped).

        Returns
        -------
        (bool, float or None)
            ``(True, avg_fidelity)`` if the fidelity gate passes, else
            ``(False, None)`` (also when the TWPA pump fails to re-level).
            On success, if ``update`` is True, the qubit's acq_threshold and
            acq_rotation are updated in place.
        """
        if relevel_pump and not self._relevel_twpa_pump():
            return False, None

        states = batched_parameter("states", batch_size=600)
        ro_cali_sched_kwargs = {
            "qubit": qubit,
            "prepared_states": states,
            "acq_protocol": "SSBIntegrationComplex",
        }  # SSBIntegrationComplex or NumericalSeparatedWeightedIntegration

        states_setpoints = np.hstack((np.zeros(num_points), np.ones(num_points)))
        ro_ds = self._run_sweep(
            readout_calibration_sched, ro_cali_sched_kwargs, states, states_setpoints,
            f"{qubit.name} Readout Calibration", 1, real_imag=True,
        )

        ro_analysis = ReadoutCalibrationAnalysis(
            dataset=ro_ds.where(ro_ds.x0 != 2, drop=True), plot_figures=plot
        )
        ro_analysis.run()
        if plot:
            ro_analysis.display_figs_mpl()

        qoi = ro_analysis.quantities_of_interest
        avg_fid = _average_fidelity(qoi)

        if avg_fid <= fidelity_threshold:
            print(f"Readout calibration failed: avg fidelity {avg_fid:.4f} "
                  f"below {fidelity_threshold}. Threshold/rotation not updated.")
            return False, None

        threshold, rotation = _threshold_and_rotation(qoi)
        if update:
            qubit.measure.acq_threshold(threshold)
            qubit.measure.acq_rotation(rotation)

        print('Readout Calibrated:')
        print(f'avg fidelity = {avg_fid:.4f}, threshold = {threshold * 1e3:.2f} mV, '
              f'rotation = {rotation:.1f} deg')

        return True, avg_fid

    @node
    def multiplexed_readout_calibration(self, qubits: Iterable[BasicTransmonElement], num_points=6000,
                                        fidelity_threshold=0.9, plot=False, update=True, relevel_pump=True):
        """Calibrate readout threshold/rotation for several qubits read out at once.

        Runs a single multiplexed IQ-blob measurement, mapping each qubit to its
        own acquisition channel (qubits[i] -> channel i, left in place), then
        analyses each qubit's blobs separately. A qubit's acq_threshold and
        acq_rotation are updated only if its own average assignment fidelity
        exceeds ``fidelity_threshold``.

        Parameters
        ----------
        qubits : Iterable[BasicTransmonElement]
            The qubits to calibrate, mapped in order to channels 0, 1, 2, ...
        num_points : int, optional
            Number of single shots per prepared state (default 6000).
        fidelity_threshold : float, optional
            Minimum average assignment fidelity to accept per qubit (default 0.9).
        plot : bool, optional
            Whether to display the analysis figures (default False).
        update : bool, optional
            Whether to write the fitted threshold/rotation back to each
            passing qubit (default True).
        relevel_pump : bool, optional
            Re-send the TWPA pump power and check its error queue first
            (default True; needs ``twpa_pump`` on the instance, else skipped).

        Returns
        -------
        (bool, dict)
            ``(all_ok, {name: fidelity, ...})``. ``all_ok`` is True only if every
            qubit passes the fidelity gate; the dict always reports each qubit's
            fidelity. Only qubits that pass have their readout params updated,
            and only if ``update`` is True. If the TWPA pump fails to re-level,
            returns ``(False, {name: None, ...})`` without measuring.
        """
        qubits = list(qubits)
        if relevel_pump and not self._relevel_twpa_pump():
            return False, {q.name: None for q in qubits}
        self._assign_acq_channels(qubits)

        states = batched_parameter("states", batch_size=600)
        ro_cali_sched_kwargs = {
            "qubits": qubits,
            "prepared_states": states,
            "acq_protocol": "SSBIntegrationComplex",
        }  # SSBIntegrationComplex or NumericalSeparatedWeightedIntegration

        states_setpoints = np.hstack((np.zeros(num_points), np.ones(num_points)))
        multi_ro_ds = self._run_sweep(
            multiplexed_readout_calibration_sched, ro_cali_sched_kwargs, states,
            states_setpoints, "Multiplexed Readout Calibration", 1,
            real_imag=True, num_channels=len(qubits),
        )

        fidelities = {}
        all_ok = True
        for i, qubit in enumerate(qubits):
            # channel i lives in y{2i}/y{2i+1}; remap it onto y0/y1 (swapping the
            # current occupants aside) so the single-qubit analysis can read it.
            if i == 0:
                ds = multi_ro_ds
            else:
                ds = multi_ro_ds.rename({
                    'y0': f'y{2 * i}_swap', 'y1': f'y{2 * i + 1}_swap',
                    f'y{2 * i}': 'y0', f'y{2 * i + 1}': 'y1',
                })

            ro_analysis = ReadoutCalibrationAnalysis(dataset=ds, plot_figures=plot)
            ro_analysis.run()
            if plot:
                ro_analysis.display_figs_mpl()

            qoi = ro_analysis.quantities_of_interest
            avg_fid = _average_fidelity(qoi)
            fidelities[qubit.name] = avg_fid

            if avg_fid > fidelity_threshold:
                threshold, rotation = _threshold_and_rotation(qoi)
                if update:
                    qubit.measure.acq_threshold(threshold)
                    qubit.measure.acq_rotation(rotation)
                print(f'{qubit.name} readout calibrated: fidelity = {avg_fid:.4f}, '
                      f'threshold = {threshold * 1e3:.2f} mV, rotation = {rotation:.1f} deg')
            else:
                all_ok = False
                print(f'{qubit.name} readout calibration failed: fidelity {avg_fid:.4f} '
                      f'below {fidelity_threshold}. Threshold/rotation not updated.')

        return all_ok, fidelities

    @node
    def ro_freq_optimization(self, qubit: BasicTransmonElement,
                             frequency_setpoints=None, freq_span=0.2e6, num_points=41,
                             repetitions=1500, plot=False, update=True, log=True):
        """Optimize the readout frequency for maximum ground/excited state SNR.

        Like ``drag_calibration``, this bypasses ``meas_ctrl``/``ScheduleGettable``
        and drives ``self.instrument_coordinator`` directly (via
        :func:`qqea.experiments.runners.readout_freq_optimization`); the raw
        data is saved to the data directory. For each swept frequency the
        schedule measures the qubit prepared in |g> and |e>; ``RO_freq_fit``
        computes the IQ-blob SNR per frequency and fits a parabola to find the
        SNR-maximizing frequency.

        Parameters
        ----------
        qubit : BasicTransmonElement
            The qubit object to calibrate.
        frequency_setpoints : np.ndarray, optional
            Readout frequencies to sweep, in Hz. Defaults to ``num_points``
            points spanning the qubit's current readout frequency
            +/- ``freq_span``.
        freq_span : float, optional
            Half-width of the default sweep (default 0.2 MHz; used only when
            ``frequency_setpoints`` is None).
        num_points : int, optional
            Number of points in the default sweep (default 41; used only when
            ``frequency_setpoints`` is None).
        repetitions : int, optional
            Number of g/e shot pairs averaged per frequency (default 1500).
        plot : bool, optional
            Whether to display the SNR-vs-frequency fit figure (default False).
        update : bool, optional
            Whether to write the optimal frequency back to the qubit on
            success (default True).
        log : bool or str, optional
            Append the scan (frequencies, IQ-blob SNR and single-shot fidelity
            per frequency, the sweep center, the result) as one JSON line to
            ``ro_freq_optimization_log.jsonl`` in the quantify data directory
            (default True), or to the file path given. Run right after
            ``resonator_calibration``, the sweep center is the fitted resonator
            frequency, so the log builds a history of fidelity vs detuning from fr.

        Returns
        -------
        (bool, float or None)
            ``(True, optimal_freq)`` if the fit is trustworthy, else
            ``(False, None)``. On success, if ``update`` is True, the qubit's
            readout clock frequency is updated in place.
        """
        self._require_instrument_coordinator("ro_freq_optimization")

        freq_center = qubit.clock_freqs.readout()
        if frequency_setpoints is None:
            frequency_setpoints = np.linspace(freq_center - freq_span, freq_center + freq_span, num_points)

        ro_freq_ds = readout_freq_optimization(
            qubit=qubit,
            frequencies=frequency_setpoints,
            instrument_coordinator=self.instrument_coordinator,
            quantum_device=self.quantum_device,
            repetitions=repetitions,
        )
        self._save_raw(ro_freq_ds, f"{qubit.name} RO frequency optimization",
                       frequency_setpoints=np.asarray(frequency_setpoints),
                       repetitions=repetitions)

        optimal_freq = self._try_fit(RO_freq_fit, ro_freq_ds, frequency_setpoints, plot=plot)

        if log:
            self._log_ro_freq_scan(qubit, ro_freq_ds, frequency_setpoints, freq_center, optimal_freq, repetitions,
                                   path=log if isinstance(log, (str, os.PathLike)) else None)

        if optimal_freq is None or not np.isfinite(optimal_freq):
            print("RO frequency optimization failed. Please check the data.")
            return False, None

        if update:
            qubit.clock_freqs.readout(optimal_freq)

        return True, optimal_freq

    @staticmethod
    def _log_ro_freq_scan(qubit, ro_freq_ds, frequency_setpoints, freq_center, optimal_freq, repetitions, path=None):
        """Append one RO-frequency scan (SNR and single-shot fidelity per frequency) as a JSON line to ``path``
        (default ``<datadir>/ro_freq_optimization_log.jsonl``). Never raises: logging must not break a calibration."""
        try:
            if path is None:
                from quantify_core.data.handling import get_datadir
                path = os.path.join(get_datadir(), "ro_freq_optimization_log.jsonl")
            g, e = _split_ge_shots(ro_freq_ds)
            snr = [float(IQ_blob_SNR(g[:, i], e[:, i])) for i in range(g.shape[1])]
            fid = [float(r[2]) for r in _discriminate_columns(g, e)]
            rec = {
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "qubit": qubit.name,
                "freq_center": float(freq_center),
                "frequencies": [float(f) for f in np.asarray(frequency_setpoints)],
                "snr": snr,
                "fidelity": fid,
                "optimal_freq": None if optimal_freq is None or not np.isfinite(optimal_freq) else float(optimal_freq),
                "repetitions": int(repetitions),
                "pulse_amp": float(qubit.measure.pulse_amp()),
                "integration_time": float(qubit.measure.integration_time()),
            }
            with open(path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except Exception as exc:  # pragma: no cover - logging only
            print(f"RO frequency scan not logged: {exc!r}")

    @node
    def readout_excitation_calibration(self, qubit: BasicTransmonElement, frequency_setpoints=None, span=300e3,
                                       step=25e3, threshold=0.005, max_shift=300e3, gap=5e-6, repetitions=3000,
                                       max_reference_p1=0.1, plot=False, update=True, log=True):
        """Move the readout frequency out of a readout-induced excitation window, if it is in one.

        A readout tone at the operating amplitude can excite the qubit once the resonator holds more photons than a
        threshold (a measurement-induced transition): every readout then leaves the qubit in |1> with some
        probability, which spoils active reset, mid-circuit and repeated readouts. The window is about the resonator
        linewidth wide and moves with the bias, so run this step after ``ro_freq_optimization`` and a
        ``readout_calibration`` at that frequency (the scan reads the qubit with the current threshold), and run
        ``readout_calibration`` again after it (the threshold must be recalibrated at a new frequency).

        Measures P(1) after a readout-port tone (the qubit's readout amplitude and duration) at each frequency of the
        sweep plus one no-tone reference (:func:`qqea.schedules.single_qubit.readout_excitation_sched`, through
        ``meas_ctrl``), and picks a frequency with
        :func:`qqea.fitting.readout.readout_excitation_select`: the current frequency if it and its neighbours are
        below ``threshold``, else the closest safe one within ``max_shift``. The readout amplitude is never changed.

        Parameters
        ----------
        qubit : BasicTransmonElement
            The qubit object to calibrate.
        frequency_setpoints : np.ndarray, optional
            Tone frequencies in Hz (ascending, evenly spaced, containing the current readout frequency). Default:
            the current readout frequency +/- ``span`` in steps of ``step``.
        span, step : float, optional
            Default sweep half-width and step in Hz (300 kHz, 25 kHz).
        threshold : float, optional
            Largest excitation above the no-tone reference counted as none (default 0.005).
        max_shift : float, optional
            Largest allowed frequency change in Hz (default 300 kHz).
        gap : float, optional
            Idle between the tone and the readout (default 5 us).
        repetitions : int, optional
            Shots per point (default 3000).
        max_reference_p1 : float, optional
            Largest P(1) of the no-tone reference accepted (default 0.1). A higher value means the qubit is not read
            as |0> after a passive reset, i.e. the threshold is not calibrated at the current readout frequency: the
            scan is then not used (excitation relative to a wrong reference would look like none).
        plot : bool, optional
            Plot excitation against the offset (default False).
        update : bool, optional
            Write the chosen frequency to ``qubit.clock_freqs.readout`` on success (default True).
        log : bool or str, optional
            Append the scan as one JSON line to ``readout_excitation_log.jsonl`` in the quantify data directory
            (default True), or to the file path given.

        Returns
        -------
        (bool, float or None)
            ``(True, frequency)`` with the chosen readout frequency (unchanged when the current one is safe), else
            ``(False, None)``. The qubit's readout frequency is updated only on success.
        """
        f_opt = qubit.clock_freqs.readout()
        if frequency_setpoints is None:
            n = int(round(span / step))
            frequency_setpoints = f_opt + step * np.arange(-n, n + 1)
        frequency_setpoints = np.asarray(frequency_setpoints, dtype=float)
        setpoints = np.append(frequency_setpoints, f_opt)       # last point: no-tone reference
        freq = batched_parameter("ro_tone_frequency", unit="Hz", label="Tone frequency", batch_size=setpoints.size)
        sched_kwargs = {"qubit": qubit, "frequencies": freq, "gap": gap, "reference_last": True,
                        "acq_protocol": "ThresholdedAcquisition"}
        ds = self._run_sweep(readout_excitation_sched, sched_kwargs, freq, setpoints, f"{qubit.name} RO excitation",
                             repetitions, soft_avg=1, real_imag=False)
        p1 = np.asarray(ds.y0.values, dtype=float)
        if all_zero_or_one(p1):
            print("RO excitation data are all 0 or 1 (readout dead or threshold off): not used.")
            return False, None
        reference = float(p1[-1])
        if not np.isfinite(reference) or reference > max_reference_p1:
            print(f"{qubit.name}: no-tone reference P(1) = {reference:.3f} > {max_reference_p1:.3f}: the readout threshold is not "
                  f"calibrated at {f_opt / 1e6:.4f} MHz (run readout_calibration first); RO excitation scan not used.")
            if log:
                self._log_ro_excitation_scan(qubit, frequency_setpoints, p1[:-1], reference, f_opt, None, threshold,
                                             repetitions, path=log if isinstance(log, (str, os.PathLike)) else None)
            return False, None
        excitation = p1[:-1] - reference
        chosen = self._try_fit(readout_excitation_select, frequency_setpoints, excitation, f_opt,
                               threshold=threshold, max_shift=max_shift, plot=plot)
        if log:
            self._log_ro_excitation_scan(qubit, frequency_setpoints, p1[:-1], reference, f_opt, chosen, threshold,
                                         repetitions, path=log if isinstance(log, (str, os.PathLike)) else None)
        if chosen is None or not np.isfinite(chosen):
            print(f"{qubit.name}: no readout frequency within {max_shift / 1e3:.0f} kHz is free of readout-induced "
                  f"excitation (threshold {threshold:.3f}); readout frequency not changed.")
            return False, None
        if chosen != f_opt:
            print(f"{qubit.name}: readout frequency moved {(chosen - f_opt) / 1e3:+.0f} kHz out of a readout-induced "
                  f"excitation window (max excitation {excitation.max():.3f}).")
            if update:
                qubit.clock_freqs.readout(chosen)
        return True, chosen

    @staticmethod
    def _log_ro_excitation_scan(qubit, frequencies, p1, reference, f_opt, chosen, threshold, repetitions, path=None):
        """Append one readout-excitation scan as a JSON line to ``path`` (default
        ``<datadir>/readout_excitation_log.jsonl``). Never raises."""
        try:
            if path is None:
                from quantify_core.data.handling import get_datadir
                path = os.path.join(get_datadir(), "readout_excitation_log.jsonl")
            rec = {
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "qubit": qubit.name,
                "f_opt": float(f_opt),
                "frequencies": [float(f) for f in np.asarray(frequencies)],
                "p1": [float(x) for x in np.asarray(p1)],
                "reference_p1": float(reference),
                "threshold": float(threshold),
                "chosen": None if chosen is None or not np.isfinite(chosen) else float(chosen),
                "repetitions": int(repetitions),
                "pulse_amp": float(qubit.measure.pulse_amp()),
                "pulse_duration": float(qubit.measure.pulse_duration()),
            }
            with open(path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except Exception as exc:  # pragma: no cover - logging only
            print(f"RO excitation scan not logged: {exc!r}")

    @node
    def ro_amp_optimization(self, qubit: BasicTransmonElement,
                            amp_setpoints=None, num_points=41,
                            repetitions=1500, plot=False, update=True):
        """Optimize the readout pulse amplitude for maximum g/e discrimination fidelity.

        Like ``ro_freq_optimization``, this drives the instrument coordinator
        directly (via :func:`qqea.experiments.runners.readout_amp_optimization`)
        and saves the raw data. For each swept amplitude the schedule measures
        the qubit prepared in |g> and |e>; ``RO_amp_fit`` runs
        ``two_state_discriminator`` per amplitude to get the average fidelity
        and the ground-state fidelity (SNR is not used here), and returns the
        amplitude that maximizes the average fidelity.

        Parameters
        ----------
        qubit : BasicTransmonElement
            The qubit object to calibrate.
        amp_setpoints : np.ndarray, optional
            Readout pulse amplitudes to sweep. Defaults to ``num_points``
            points spanning 0.8x-1.2x the qubit's current readout pulse
            amplitude.
        num_points : int, optional
            Number of points in the default sweep (default 41; used only when
            ``amp_setpoints`` is None).
        repetitions : int, optional
            Number of g/e shot pairs averaged per amplitude (default 1500).
        plot : bool, optional
            Whether to display the fidelity-vs-amplitude fit figure (default False).
        update : bool, optional
            Whether to write the optimal amplitude back to the qubit on
            success (default True).

        Returns
        -------
        (bool, float or None)
            ``(True, optimal_amp)`` if the fit is trustworthy, else
            ``(False, None)``. On success, if ``update`` is True, the qubit's
            readout pulse amplitude is updated in place.
        """
        self._require_instrument_coordinator("ro_amp_optimization")

        if amp_setpoints is None:
            base_amp = qubit.measure.pulse_amp()
            amp_setpoints = np.linspace(base_amp * 0.8, base_amp * 1.2, num_points)

        ro_amp_ds = readout_amp_optimization(
            qubit=qubit,
            amps=amp_setpoints,
            instrument_coordinator=self.instrument_coordinator,
            quantum_device=self.quantum_device,
            repetitions=repetitions,
        )
        self._save_raw(ro_amp_ds, f"{qubit.name} RO amplitude optimization",
                       amp_setpoints=np.asarray(amp_setpoints), repetitions=repetitions)

        optimal_amp = self._try_fit(RO_amp_fit, ro_amp_ds, amp_setpoints, plot=plot)

        if optimal_amp is None or not np.isfinite(optimal_amp):
            print("RO amplitude optimization failed. Please check the data.")
            return False, None

        if update:
            qubit.measure.pulse_amp(optimal_amp)

        return True, optimal_amp

    @node
    def ro_len_optimization(self, qubit: BasicTransmonElement,
                            len_setpoints=None, num_points=41,
                            repetitions=1500, plot=False, update=True):
        """Optimize the readout duration for maximum g/e discrimination fidelity.

        Like ``ro_amp_optimization``, this drives the instrument coordinator
        directly (via :func:`qqea.experiments.runners.readout_len_optimization`)
        and saves the raw data, sweeping the readout pulse duration and
        integration time together (both set to the same swept value per point)
        via ``SSBIntegrationComplex`` acquisitions. ``RO_len_fit`` runs
        ``two_state_discriminator`` per duration to get the average fidelity
        and the ground-state fidelity, and returns the duration that maximizes
        the average fidelity.

        Parameters
        ----------
        qubit : BasicTransmonElement
            The qubit object to calibrate.
        len_setpoints : np.ndarray, optional
            Readout durations to sweep, in seconds. Defaults to
            ``num_points`` points spaced 0.1 us apart, centred on the qubit's
            current readout pulse duration.
        num_points : int, optional
            Number of points in the default sweep (default 41; used only when
            ``len_setpoints`` is None).
        repetitions : int, optional
            Number of g/e shot pairs averaged per duration (default 1500).
        plot : bool, optional
            Whether to display the fidelity-vs-duration fit figure (default False).
        update : bool, optional
            Whether to write the optimal duration back to the qubit on
            success (default True).

        Returns
        -------
        (bool, float or None)
            ``(True, optimal_duration)`` if the fit is trustworthy, else
            ``(False, None)``. On success, if ``update`` is True, the qubit's
            readout pulse duration and integration time are both updated in
            place.
        """
        self._require_instrument_coordinator("ro_len_optimization")

        if len_setpoints is None:
            base_len = qubit.measure.pulse_duration()
            len_setpoints = base_len + 0.1e-6 * (np.arange(num_points) - num_points // 2)

        ro_len_ds = readout_len_optimization(
            qubit=qubit,
            lens=len_setpoints,
            instrument_coordinator=self.instrument_coordinator,
            quantum_device=self.quantum_device,
            repetitions=repetitions,
        )
        self._save_raw(ro_len_ds, f"{qubit.name} RO duration optimization",
                       len_setpoints=np.asarray(len_setpoints), repetitions=repetitions)

        optimal_duration = self._try_fit(RO_len_fit, ro_len_ds, len_setpoints, plot=plot)

        if optimal_duration is None or not np.isfinite(optimal_duration):
            print("RO duration optimization failed. Please check the data.")
            return False, None

        if update:
            qubit.measure.pulse_duration(optimal_duration)
            qubit.measure.integration_time(optimal_duration)

        return True, optimal_duration

    @node
    def ro_weight_calibration(self, qubit: BasicTransmonElement, lo_freq=None,
                              division_length=10, repetitions=5000,
                              plot=False, update=True):
        """Extract matched-filter readout integration weights from averaged g/e traces.

        Like ``drag_calibration``, this drives the instrument coordinator
        directly (via :func:`qqea.experiments.runners.readout_weight_optimization`),
        since it needs the raw Trace acquisition; both traces are saved to
        the data directory. Acquires one hardware-averaged Trace for the qubit
        prepared in |g> and one for |e> (averaged over ``repetitions``), then
        ``readout_weight_extractor`` demodulates both and derives the
        matched-filter weight functions from their normalized difference.

        Parameters
        ----------
        qubit : BasicTransmonElement
            The qubit object to calibrate.
        lo_freq : float, optional
            Readout LO frequency, needed to demodulate the raw trace to
            baseband. Defaults to the LO frequency configured for this
            qubit's readout portclock in
            ``quantum_device.generate_hardware_config()``.
        division_length : int, optional
            Number of consecutive 1 ns samples averaged into each weight bin
            before upsampling back (default 10; smooths noise out of the
            weight function).
        repetitions : int, optional
            Hardware averages for the g/e trace pair (default 5000).
        plot : bool, optional
            Whether to display the extracted weight functions (default False).
        update : bool, optional
            Whether to write the extracted weights back to the qubit on
            success (default True).

        Returns
        -------
        (bool, (np.ndarray, np.ndarray) or None)
            ``(True, (weights_a, weights_b))`` if extraction succeeds, else
            ``(False, None)``. On success, if ``update`` is True, the qubit's
            acq_weights_a/acq_weights_b are updated in place.
        """
        self._require_instrument_coordinator("ro_weight_calibration")

        if lo_freq is None:
            portclock = f"{qubit.name}:res-{qubit.name}.ro"
            lo_freq = (
                self.quantum_device.generate_hardware_config()
                ['hardware_options']['modulation_frequencies'][portclock]['lo_freq']
            )

        g_trace, e_trace = readout_weight_optimization(
            qubit=qubit,
            instrument_coordinator=self.instrument_coordinator,
            quantum_device=self.quantum_device,
            repetitions=repetitions,
        )
        for state, trace in (("g", g_trace), ("e", e_trace)):
            self._save_raw(trace, f"{qubit.name} RO weight trace {state}",
                           prepared_state=state, repetitions=repetitions)

        weights = self._try_fit(
            readout_weight_extractor, g_trace, e_trace, qubit, lo_freq,
            division_length=division_length, plot=plot,
        )

        if weights is None:
            print("Readout weight calibration failed. Please check the data.")
            return False, None

        weights_a, weights_b = weights
        if update:
            qubit.measure.acq_weights_a(weights_a)
            qubit.measure.acq_weights_b(weights_b)

        return True, weights
