import logging
import numpy as np
from typing import Optional, Generator, Union, Literal, Any
from pathlib import Path

from ..apps.response_matrix import ResponseMatrix
from .bba import BBA_Measurement, BBACode
from .response import ResponseMeasurement, ResponseCode
from .dispersion import DispersionMeasurement, DispersionCode
from .interface import AbstractInterface

logger = logging.getLogger(__name__)

def orbit_correction(interface: AbstractInterface, response_matrix: ResponseMatrix, method='svd_cutoff',
                     parameter: Union[int,float] = 0, reference: Optional[np.ndarray] = None,
                     gain: float = 1, virtual: bool = False, plane: Optional[Literal['H', 'V']] = None,
                     rf: bool  = False, apply: bool = False, virtual_target: float = 0,
                     gain_rf: float = 1, zerosum: Optional[bool] = None, solver: Optional[Any] = None):

    if zerosum is not None:
        logger.warning('`zerosum` argument in ResponseMatrix.solve is deprecated. Please use `virtual` instead.')
        virtual = zerosum

    correctors = response_matrix.input_names
    assert correctors is not None, 'Corrector names are undefined in the response matrix'

    if not apply and gain != 1:
        logger.warning("Gain is set but apply is False, gain will have no effect.")

    orbit_x, orbit_y = interface.get_orbit()
    orbit = np.concatenate((orbit_x.flatten(order='F'), orbit_y.flatten(order='F')))

    if reference is not None:
        assert len(reference) == len(orbit), "Reference orbit has wrong length"
        orbit -= reference

    trim_list = -response_matrix.solve(
        orbit,
        method=method,
        parameter=parameter,
        virtual=virtual,
        plane=plane,
        rf=rf,
        virtual_target=virtual_target,
        solver=solver
    )

    corrector_trims = {corr: trim for corr, trim in zip(correctors, trim_list, strict=False) if trim != 0}
    trims = corrector_trims.copy()
    # if rf is selected, trim_list will be larger than correctors by one element. The last element is the rf frequency.
    if rf:
        trims['rf'] = trim_list[-1]

    if apply:
        data = interface.get_many(correctors)
        for corr, trim in corrector_trims.items():
            data[corr] += trim * gain
        interface.set_many(data)
        if rf and trims['rf'] != 0:
            f_rf = interface.get_rf_main_frequency()
            interface.set_rf_main_frequency(f_rf + gain_rf * trims['rf'])

    return trims

def measure_bba(interface: AbstractInterface, bpm_name, config: dict, shots_per_orbit: int = 1,
                n_corr_steps: int = 7, bipolar: bool = True, skip_save: bool = False,
                folder_to_save: Optional[Path] = None, plane: Optional[str] = None,
                skip_cycle: bool = False, live_ios: bool = False) -> Generator:

    if folder_to_save is None:
        folder_to_save = Path('data')

    if not skip_save:
        assert folder_to_save.exists(), f'Path {folder_to_save.resolve()} does not exist.'
        assert folder_to_save.is_dir(), f'Path {folder_to_save.resolve()} is not a directory.'

    if 'QUAD_is_skew' in config:
        logger.warning('DEPRECATION: QUAD_is_skew in BBA config should no longer be used!')
        if config['QUAD_is_skew']:
            config['magnet_type'] = "skew_quadrupole"
        else:
            config['magnet_type'] = "normal_quadrupole"

    for word in ['QUAD', 'HCORR', 'HCORR_delta', 'QUAD_dk_H', 'VCORR', 'VCORR_delta', 'QUAD_dk_V', 'magnet_type', 'number']:
        assert word in config, f'{word} is not in configuration.'

    measurement = BBA_Measurement(bpm=bpm_name,
                                  quadrupole=config['QUAD'],
                                  h_corrector=config['HCORR'],
                                  v_corrector=config['VCORR'],
                                  dk0l_x=config['HCORR_delta'],
                                  dk1l_x=config['QUAD_dk_H'],
                                  dk0l_y=config['VCORR_delta'],
                                  dk1l_y=config['QUAD_dk_V'],
                                  magnet_type=config['magnet_type'],
                                  n0=n_corr_steps,
                                  bpm_number=config['number'],
                                  shots_per_orbit=shots_per_orbit,
                                  bipolar=bipolar,
                                  live_ios=live_ios,
                                 )

    generator = measurement.generate(interface=interface, plane=plane, skip_cycle=skip_cycle)

    # run measurement loop
    for code in generator:
        logger.debug(f'    Got code: {code}')
        if not skip_save and code is BBACode.HORIZONTAL_DONE:
            measurement.H_data.save(folder_to_save=folder_to_save)
        if not skip_save and code is BBACode.VERTICAL_DONE:
            measurement.V_data.save(folder_to_save=folder_to_save)
        if not skip_save and code is BBACode.HORIZONTAL_VERTICAL_DONE:
            measurement.HV_data.save(folder_to_save=folder_to_save)
        yield code, measurement 

def measure_ORM(interface: AbstractInterface, corrector_names: list[str], delta: Union[float, list[float]],
                shots_per_orbit: int = 1, bipolar=True, skip_save: bool = False, save_every: Optional[int] = None,
                folder_to_save: Optional[Path] = None):

    if folder_to_save is None:
        folder_to_save = Path('data')

    if not skip_save:
        assert folder_to_save.exists(), f'Path {folder_to_save.resolve()} does not exist.'
        assert folder_to_save.is_dir(), f'Path {folder_to_save.resolve()} is not a directory.'

    orbit_x, orbit_y = interface.get_orbit()
    n_outputs = len(orbit_x) + len(orbit_y)

    measurement = ResponseMeasurement(inputs_delta=delta,
                                      shots_per_orbit=shots_per_orbit,
                                      bipolar=bipolar,
                                      input_names=corrector_names,
                                      n_outputs=n_outputs)

    generator = measurement.generate(interface=interface, get_output=interface.get_orbit)
    for code in generator:
        if not skip_save and code is ResponseCode.MEASURING:
            if save_every is not None and measurement.last_number % save_every == 0:
                measurement.response_data.save(folder_to_save=folder_to_save)

        if not skip_save and code is ResponseCode.DONE:
            measurement.response_data.save(folder_to_save=folder_to_save)
        yield code, measurement


def measure_dispersion(interface: AbstractInterface, delta: float, shots_per_orbit: int = 1,
                       bipolar=True, skip_save: bool = False, folder_to_save: Optional[Path] = None) -> Generator:

    if folder_to_save is None:
        folder_to_save = Path('data')

    if not skip_save:
        assert folder_to_save.exists(), f'Path {folder_to_save.resolve()} does not exist.'
        assert folder_to_save.is_dir(), f'Path {folder_to_save.resolve()} is not a directory.'

    measurement = DispersionMeasurement(delta=delta,
                                        shots_per_orbit=shots_per_orbit,
                                        bipolar=bipolar)

    generator = measurement.generate(interface=interface, get_output=interface.get_orbit)
    for code in generator:
        if not skip_save and code is DispersionCode.DONE:
            measurement.dispersion_data.save(folder_to_save=folder_to_save)
        yield code, measurement
