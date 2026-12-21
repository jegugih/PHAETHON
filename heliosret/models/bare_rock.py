""" bare surface and geometric transit model configuration """
from ..engines.redistribution import F_DAYSIDE
from ..io.paths import convert_to_stored_path
from ..io.stellar import find_finest_star_dataset
from .configuration import N_RINGS, SPECTRUM_GRIDS
from .planet import Planet


class BareRock(Planet):
    """ a planet without an atmosphere, at full phase: every point of the dayside in local radiative equilibrium
    (Gauss-Legendre rings), with thermal beaming f_beam; its transit is flat at (Rp/R*)^2 """

    def __init__(self, star=None, T_eff=None, Rp_Rs=None, a_Rs=None, R_star=None, sw_cutoff_um=None, dayside="rings", f=F_DAYSIDE,
                 star_name=None, T_star=None, opacity_dir=None, spectrum_grid="finest", band_table=None, **values):
        """
        For a transit alone, give just Rp_Rs or assign it a prior in the retrieval.
        For emission, give star, T_eff and a_Rs (or T_eq0) as for Atmosphere.
        R_star:       stellar radius [R_Sun]: accepted so that one set of arguments describes both models; not used
        sw_cutoff_um: wavelength [um] where the shortwave albedo A_sw drops to zero. Without a fixed
                      value or a prior the albedo is grey.
        dayside:      "rings" (local equilibrium, T = (4 mu)^1/4 T_eq0 with mu the cosine of the stellar zenith angle,
                      plus thermal beaming f_beam) or "uniform" (one temperature, T = (4 f)^1/4 T_eq0 with the
                      redistribution factor f, default 2/3: no redistribution; Wogan et al. 2026)
        opacity_dir:  k-distribution tables whose wavelength grid covers the stellar spectrum (its bolometric scaling)
        spectrum_grid: the wavelengths of the spectrum and its band averages: "finest", the finest grid of the star
                      file, or "opacity", that of opacity_dir (R = 50 by default, as an atmosphere's dayside spectrum)
        band_table:   optional (minimum, maximum, step) in K for linearly interpolated likelihoods.
                      Kept spectra, changed cutoffs and temperatures outside the table use direct quadrature.
        values:       A_sw, f_beam
        """
        self.gases, self.composition, self.fill = [], None, None
        self._spectra_forwards = {}
        self.transit_only = star is None
        # A geometric transit needs no stellar spectrum, opacities or thermal parameters.
        if self.transit_only:
            legacy_cutoff = values.pop("albedo_cutoff_um", None)
            if any(value is not None for value in (T_eff, a_Rs, T_star, star_name, opacity_dir, sw_cutoff_um,
                                                   legacy_cutoff, band_table)) or values:
                raise ValueError("give only Rp_Rs for a transit-only BareRock or supply a star for emission")
            self.arguments = dict(Rp_Rs=Rp_Rs)
            self.band_table = self.sw_cutoff_um = None
            self._set_values(dict(Rp_Rs=Rp_Rs), {})
            return

        # The thermal model also provides the geometric transit when both are fitted.
        if T_eff is None:
            raise ValueError("bare-rock emission requires T_eff")
        self.arguments = dict(star=convert_to_stored_path(star), T_eff=T_eff, Rp_Rs=Rp_Rs, a_Rs=a_Rs, R_star=R_star,
                              dayside=dayside, f=f, star_name=star_name, T_star=T_star,
                              opacity_dir=None if opacity_dir is None else convert_to_stored_path(opacity_dir),
                              spectrum_grid=spectrum_grid, **values)
        self.band_table = None
        if band_table is not None:
            from ..engines.band_table import temperature_range
            self.band_table = temperature_range(*band_table)
            self.arguments["band_table"] = list(self.band_table)
        if dayside not in ("rings", "uniform"):
            raise ValueError("dayside must be 'rings' or 'uniform'")
        if spectrum_grid not in SPECTRUM_GRIDS:
            raise ValueError("spectrum_grid must be one of {}".format(SPECTRUM_GRIDS))
        self._set_up_cutoff(sw_cutoff_um, values)
        self.dayside, self.f = dayside, float(f)
        self._set_up_star(star, star_name, opacity_dir)
        # the spectrum the bands are integrated on
        self.spectrum_dataset = (find_finest_star_dataset(self.star, self.star_name) if spectrum_grid == "finest"
                                  else self.star_dataset)
        self.T_star = float(T_eff if T_star is None else T_star)
        self._set_values(dict(values, T_eff=T_eff, Rp_Rs=Rp_Rs, a_Rs=a_Rs, sw_cutoff_um=self.sw_cutoff_um),
                         {"A_sw": 0.0, **({"f_beam": 0.0} if dayside == "rings" else {})})
        if self.get_value("a_Rs") is None:
            raise ValueError("give the orbital distance a_Rs (or T_eq0)")

    def list_parameters(self, composition=None, fill=None):
        """ returns the names of the model's parameters """
        if self.transit_only:
            return ["Rp_Rs"]
        return ["Rp_Rs", "a_Rs", "T_eq0", "T_eff", "A_sw", "sw_cutoff_um"] + (["f_beam"] if self.dayside == "rings" else [])

    def find_missing_parameters(self, given, composition=None, fill=None):
        """ returns the radius ratio if it has neither a value nor a prior """
        return [] if "Rp_Rs" in given else ["Rp_Rs"]

    def make_reference(self, **changes):
        """Use direct quadrature as the reference for a tabulated likelihood."""
        if self.band_table is None:
            return None
        return self.copy(**dict(changes, band_table=None))

    def make_forward(self, eclipse=None, transit=None, composition=None, fill=None, clr_x_min=None, fixed=None):
        """ returns the engine (heliosret.engines.bare_rock.BareRockForward) for eclipse and transit Datasets; fixed: the fixed
        parameters, in place of the model's values """
        from ..engines.bare_rock import BareRockForward
        if self.transit_only:
            return BareRockForward(None, None, eclipse, transit=transit,
                                   fixed=self.make_fixed() if fixed is None else fixed)

        forward = BareRockForward((self.star, self.spectrum_dataset), self.T_star, eclipse,
                                  scaling=(self.star_dataset, self.opacity_dir), f=self.f,
                                  fixed=self.make_fixed() if fixed is None else fixed,
                                  sw_cutoff_um=self.sw_cutoff_um,
                                  n_rings=N_RINGS if self.dayside == "rings" else None, transit=transit)
        if self.band_table is not None:
            forward.prepare_band_table(*self.band_table)
        return forward
