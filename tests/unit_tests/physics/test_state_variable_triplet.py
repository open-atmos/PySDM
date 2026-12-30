"""dimensionality checks"""

from PySDM import physics
from PySDM.formulae import Formulae
from PySDM.physics import state_variable_triplet as svp
from PySDM.physics.dimensional_analysis import DimensionalAnalysis


class TestLibcloudphPlusPlus:
    """libcloudph++ formulae"""

    # pylint:disable=missing-function-docstring

    @staticmethod
    def test_unit_temperature():
        with DimensionalAnalysis():
            # arrange
            constants = Formulae().constants
            rhod = 1 * physics.si.kg / physics.si.m**3
            thd = 300 * physics.si.K

            # act
            temperature = svp.LibcloudphPlusPlus.T(constants, rhod, thd)

            # assert
            assert temperature.check("[temperature]")

    @staticmethod
    def test_unit_pressere():
        with DimensionalAnalysis():
            # arrange
            constants = Formulae().constants
            rhod = 1 * physics.si.kg / physics.si.m**3
            temperature = 300 * physics.si.K
            water_vapour_mixing_ratio = 0.001

            # act
            pressure = svp.LibcloudphPlusPlus.p(
                constants, rhod, temperature, water_vapour_mixing_ratio
            )

            # assert
            assert pressure.check("[pressure]")

    @staticmethod
    def test_unit_vapour_pressere():
        with DimensionalAnalysis():
            # arrange
            constants = Formulae().constants
            pressure = 1005 * physics.si.hPa
            water_vapour_mixing_ratio = 0.001

            # act
            vapour_pressure = svp.LibcloudphPlusPlus.pv(
                constants, pressure, water_vapour_mixing_ratio
            )

            # assert
            assert vapour_pressure.check("[pressure]")

    @staticmethod
    def test_unit_dthd_dt():
        with DimensionalAnalysis():
            # arrange
            constants = Formulae().constants
            rhod = 1 * physics.si.kg / physics.si.m**3
            thd = 290 * physics.si.K
            temperature = 300 * physics.si.K
            d_water_vapour_mixing_ratio__dt = 0.001 / physics.si.s
            lv = 1000 * physics.si.kJ / physics.si.kg

            # act
            dthd_dt = svp.LibcloudphPlusPlus.dthd_dt(
                constants, rhod, thd, temperature, d_water_vapour_mixing_ratio__dt, lv
            )

            # assert
            assert dthd_dt.check("[temperature]/[time]")

    @staticmethod
    def test_unit_th_dry():
        with DimensionalAnalysis():
            # arrange
            constants = Formulae().constants
            th_std = 300 * physics.si.K
            water_vapour_mixing_ratio = 0.001

            # act
            th_dry = svp.LibcloudphPlusPlus.th_dry(
                constants, th_std, water_vapour_mixing_ratio
            )

            # assert
            assert th_dry.check("[temperature]")

    @staticmethod
    def test_unit_rho_d():
        with DimensionalAnalysis():
            # arrange
            constants = Formulae().constants
            pressure = 1000 * physics.si.hPa
            water_vapour_mixing_ratio = 0.001
            theta_std = 300 * physics.si.K

            # act
            rho_d = svp.LibcloudphPlusPlus.rho_d(
                constants, pressure, water_vapour_mixing_ratio, theta_std
            )

            # assert
            assert rho_d.check("[density]")

    @staticmethod
    def test_unit_rho_of_rhod_and_water_vapour_mixing_ratio():
        with DimensionalAnalysis():
            # arrange
            rhod = 1 * physics.si.kg / physics.si.m**3
            water_vapour_mixing_ratio = 0.001

            # act
            rho = svp.LibcloudphPlusPlus.rho_of_rhod_and_water_vapour_mixing_ratio(
                rhod,
                water_vapour_mixing_ratio,
            )

            # assert
            assert rho.check("[density]")

    @staticmethod
    def test_unit_rhod_of_pd_temperature():
        with DimensionalAnalysis():
            # arrange
            constants = Formulae().constants
            pd = 900 * physics.si.hPa
            temperature = 300 * physics.si.K

            # act
            rhod = svp.LibcloudphPlusPlus.rhod_of_pd_T(
                constants,
                pd,
                temperature,
            )

            # assert
            assert rhod.check("[density]")
