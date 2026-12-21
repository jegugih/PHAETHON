"""Element inventories of equilibrium atmospheres with prescribed molecular VMRs."""
import importlib.util
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from heliosret.io.paths import HELIOS_DIR
from heliosret.chemistry.equilibrium import chemistry_settings, equilibrium_options, prescribed_profiles


class Options(unittest.TestCase):
    def test_no_hybrid_setting_in_rce(self):
        settings = chemistry_settings({}, ["H2", "He"], "rce")
        self.assertNotIn("element_budget", equilibrium_options(settings, dict(log_Z=0., C_O=.55)))
        with self.assertRaises(ValueError):
            chemistry_settings(dict(free_gases=["H2O"]), ["H2", "H2O"], "rce")


class ElementBudget(unittest.TestCase):
    gases = "H2 He H2O CH4 CO CO2 NH3 HCN C2H2 H2S SO2 PH3 OCS CS2 N2".split()

    @classmethod
    def setUpClass(cls):
        tables = Path(os.environ.get("FASTCHEM_DATA", "~/FastChem/input")).expanduser()
        if not importlib.util.find_spec("pyfastchem") or not (tables / "logK/logK.dat").is_file():
            raise unittest.SkipTest("requires pyfastchem and the FastChem gas and condensate tables")
        if not (Path(HELIOS_DIR) / "source/chemistry.py").is_file():
            raise unittest.SkipTest("requires HELIOS-EOS")
        sys.path.insert(0, HELIOS_DIR)
        cls.addClassCleanup(sys.path.remove, HELIOS_DIR)
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name) / "elements.dat"
        cls.path.write_text("# log epsilon\ne- 0\nC 8.46\nH 12\nHe 10.914\nN 7.83\nO 8.69\nP 5.41\nS 7.12\n")
        cls.options = dict(elements=str(cls.path), metallicity=1., c_to_o=.55, condensation="none")

    def profiles(self, fixed, **changes):
        y = prescribed_profiles(self.gases, dict(self.options, **changes),
                                np.array([900., 800., 700.]), np.array([1., .1, .01]), fixed)
        np.testing.assert_allclose(sum(y.values()), 1., atol=2.e-15, rtol=0.)
        for gas, vmr in fixed.items():
            np.testing.assert_array_equal(y[gas], np.full(3, vmr))
        return y

    def test_repeated_gas_phase_initialization(self):
        from heliosret.chemistry.networks import get_solver
        from source.chemistry import Chemistry

        # Changing C/O and metallicity cannot carry one planet's inventory into the next.
        original = self.profiles({})
        solver = get_solver(self.options)
        changed = dict(self.options, metallicity=12., c_to_o=.83)
        self.assertIs(get_solver(changed), solver)
        fresh = Chemistry(str(self.path), metallicity=12., c_to_o=.83)
        np.testing.assert_array_equal(solver.abundances, fresh.abundances)
        current = self.profiles({}, metallicity=12., c_to_o=.83)
        again = self.profiles({})
        self.assertFalse(np.allclose(original["H2O"], current["H2O"]))
        for gas in original:
            np.testing.assert_allclose(original[gas], again[gas], rtol=1.e-10, atol=0.)

        # A replacement of the same byte length must invalidate the network.
        path = self.path.with_name("replacement.dat")
        path.write_text(self.path.read_text())
        options = dict(self.options, elements=str(path))
        before = get_solver(options)
        path.write_text(path.read_text().replace("S 7.12", "S 7.42"))
        after = get_solver(options)
        self.assertIsNot(before, after)
        self.assertFalse(np.array_equal(before.abundances, after.abundances))

    def test_joint_reservations(self):
        fixed = dict(CS2=4.e-6, OCS=3.e-6, H2O=1.e-4)
        y = self.profiles(fixed)
        again = self.profiles(dict(reversed(list(fixed.items()))))
        for gas in y:
            np.testing.assert_allclose(y[gas], again[gas], rtol=1.e-9)
        hydrogen = (2*(y["H2"] + y["H2O"] + y["H2S"] + y["C2H2"])
                    + 4*y["CH4"] + 3*(y["NH3"] + y["PH3"]) + y["HCN"])
        sulfur = 2*y["CS2"] + y["OCS"] + y["SO2"] + y["H2S"]
        carbon = y["CH4"] + y["CO"] + y["CO2"] + y["HCN"] + y["OCS"] + y["CS2"] + 2*y["C2H2"]
        # A few minor species outside the opacity list also carry these elements.
        np.testing.assert_allclose(sulfur / hydrogen, 10**-4.88, rtol=1.e-4)
        np.testing.assert_allclose(carbon / hydrogen, .55 * 10**-3.31, rtol=1.e-4)

    def test_sulfur_then_carbon_exhaustion_and_recovery(self):
        partial = self.profiles(dict(CS2=1.e-4))
        for gas in ("H2S", "SO2", "OCS"):
            np.testing.assert_array_equal(partial[gas], 0.)
        self.assertTrue(np.all(partial["CH4"] > 0.))
        depleted = self.profiles(dict(CS2=1.e-3))
        for gas in ("CO", "CH4", "CO2", "HCN", "C2H2", "H2S", "SO2", "OCS"):
            np.testing.assert_array_equal(depleted[gas], 0.)
        self.assertTrue(np.all(depleted["H2O"] > 0.))
        recovered = self.profiles(dict(CS2=1.e-4), metallicity=20.)
        self.assertTrue(np.all(recovered["H2S"] > 0.))
        legacy = self.profiles(dict(CS2=1.e-3), element_budget=False)
        self.assertTrue(np.all(legacy["H2S"] > 0.))

    def test_reserving_equilibrium_value_recovers_other_gas_ratios(self):
        from source.chemistry import Chemistry
        temperature, pressure = np.array([950.]), np.array([.1])
        chemistry = Chemistry(str(self.path), c_to_o=.55)
        fractions, _, _ = chemistry.calculate_gas(temperature, pressure * 1.e6)
        original = prescribed_profiles(self.gases, self.options, temperature, pressure, {})
        for gas, name in (("CO", "C1O1"), ("H2O", "H2O1"), ("H2", "H2")):
            fixed = {gas: fractions[0, chemistry.index[name]]}
            y = prescribed_profiles(self.gases, self.options, temperature, pressure, fixed)
            for other in set(y) - {gas}:
                np.testing.assert_allclose(y[other] / y["He"], original[other] / original["He"], rtol=3.e-5)

    def test_rainout_carries_only_the_condensed_residue_upward(self):
        def solve(mode):
            return prescribed_profiles(self.gases, dict(self.options, condensation=mode),
                                       np.array([1300., 380., 260., 200., 350.]),
                                       np.geomspace(10., .001, 5), dict(CS2=2.e-4))
        cold_trap = solve("rainout")
        self.assertLess(cold_trap["H2O"][-1], .4 * solve("equilibrium")["H2O"][-1])
        np.testing.assert_array_equal(cold_trap["CS2"], 2.e-4)
        np.testing.assert_array_equal(cold_trap["H2S"], 0.)

    def test_missing_sulfur_does_not_waive_the_carbon_debit(self):
        path = self.path.with_name("no_sulfur.dat")
        path.write_text(self.path.read_text().replace("S 7.12\n", ""))
        y = prescribed_profiles(["H2", "He", "CH4", "CO", "H2O", "CS2"],
                                dict(self.options, elements=str(path)), [800.], [.1], dict(CS2=.01))
        np.testing.assert_array_equal(y["CH4"], 0.)
        np.testing.assert_array_equal(y["CS2"], .01)

    def test_invalid_fractions_and_aliases(self):
        for value in (-1., 1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                self.profiles(dict(CS2=value))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prescribed_profiles(self.gases + ["COS"], self.options, [900.], [1.], dict(OCS=1.e-5))


if __name__ == "__main__":
    unittest.main()
