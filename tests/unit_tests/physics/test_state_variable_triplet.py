import pytest
import numpy as np

from PySDM import physics
from PySDM.formulae import _choices, Formulae
from PySDM.physics import state_variable_triplet
from PySDM.physics.dimensional_analysis import DimensionalAnalysis


class TestLibcloudphPlusPlus:
    @staticmethod
    def test_unit_temperature():
        """checks dimensionality of the returned value"""
        with DimensionalAnalysis():
            # arrange
            constants = Formulae().constants
            rhod = 1 * physics.si.kg / physics.si.m**3
            thd = 300 * physics.si.K

            # act
            temperature = state_variable_triplet.LibcloudphPlusPlus.T(
                constants, rhod, thd
            )

            # assert
            assert temperature.check("[temperature]")

    @staticmethod
    def test_unit_pressere():
        """checks dimensionality of the returned value"""
        with DimensionalAnalysis():
            # arrange
            constants = Formulae().constants
            rhod = 1 * physics.si.kg / physics.si.m**3
            temperature = 300 * physics.si.K
            water_vapour_mixing_ratio = 0.001

            # act
            pressure = state_variable_triplet.LibcloudphPlusPlus.p(
                constants, rhod, temperature, water_vapour_mixing_ratio
            )

            # assert
            assert pressure.check("[pressure]")

    @staticmethod
    def test_unit_vapour_pressere():
        """checks dimensionality of the returned value"""
        with DimensionalAnalysis():
            # arrange
            constants = Formulae().constants
            pressure = 1005 * physics.si.hPa
            water_vapour_mixing_ratio = 0.001

            # act
            vapour_pressure = state_variable_triplet.LibcloudphPlusPlus.pv(
                constants, pressure, water_vapour_mixing_ratio
            )

            # assert
            assert vapour_pressure.check("[pressure]")

    @staticmethod
    def test_unit_dthd_dt():
        """checks dimensionality of the returned value"""
        with DimensionalAnalysis():
            # arrange
            constants = Formulae().constants
            rhod = 1 * physics.si.kg / physics.si.m**3
            thd = 290 * physics.si.K
            temperature = 300 * physics.si.K
            d_water_vapour_mixing_ratio__dt = 0.001 / physics.si.s
            lv = 1000 * physics.si.kJ / physics.si.kg

            # act
            dthd_dt = state_variable_triplet.LibcloudphPlusPlus.dthd_dt(
                constants, rhod, thd, temperature, d_water_vapour_mixing_ratio__dt, lv
            )

            # assert
            assert dthd_dt.check("[temperature]/[time]")

    @staticmethod
    def test_unit_th_dry():
        """checks dimensionality of the returned value"""
        with DimensionalAnalysis():
            # arrange
            constants = Formulae().constants
            th_std = 300 * physics.si.K
            water_vapour_mixing_ratio = 0.001

            # act
            th_dry = state_variable_triplet.LibcloudphPlusPlus.th_dry(
                constants, th_std, water_vapour_mixing_ratio
            )

            # assert
            assert th_dry.check("[temperature]")

    @staticmethod
    def test_unit_rho_d():
        """checks dimensionality of the returned value"""
        with DimensionalAnalysis():
            # arrange
            constants = Formulae().constants
            pressure = 1000 * physics.si.hPa
            water_vapour_mixing_ratio = 0.001
            theta_std = 300 * physics.si.K

            # act
            rho_d = state_variable_triplet.LibcloudphPlusPlus.rho_d(
                constants, pressure, water_vapour_mixing_ratio, theta_std
            )

            # assert
            assert rho_d.check("[density]")

    @staticmethod
    def test_unit_rho_of_rhod_and_water_vapour_mixing_ratio():
        """checks dimensionality of the returned value"""
        with DimensionalAnalysis():
            # arrange
            rhod = 1 * physics.si.kg / physics.si.m**3
            water_vapour_mixing_ratio = 0.001

            # act
            rho = state_variable_triplet.LibcloudphPlusPlus.rho_of_rhod_and_water_vapour_mixing_ratio(
                rhod,
                water_vapour_mixing_ratio,
            )

            # assert
            assert rho.check("[density]")

    @staticmethod
    def test_unit_rhod_of_pd_T():
        """checks dimensionality of the returned value"""
        with DimensionalAnalysis():
            # arrange
            constants = Formulae().constants
            pd = 900 * physics.si.hPa
            temperature = 300 * physics.si.K

            # act
            rhod_of_pd_T = state_variable_triplet.LibcloudphPlusPlus.rhod_of_pd_T(
                constants,
                pd,
                temperature,
            )

            # assert
            assert rhod_of_pd_T.check("[density]")
