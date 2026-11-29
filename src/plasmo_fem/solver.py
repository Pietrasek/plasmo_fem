"""
Rdzeń solvera pełnofalowego 3D FEM (NGSolve / Netgen) dla równania wektorowego Helmholtza.

Sformułowanie wariacyjne w przestrzeni elementów brzegowych Nédéleca `HCurl`
(brak modów pasożytniczych / spurious modes, dowolny rząd `order=2` lub `3`):

  1. Fala płaska (sformułowanie pola rozproszonego / scattered-field):
       curl(curl(E_sc)) - k0^2 * eps_r * E_sc = k0^2 * (eps_r - eps_bg) * E_inc
     z E_tot = E_inc + E_sc.

  2. Lokalny emiter kwantowy — dipol elektryczny (dwa tryby):
     a) `scattered_dipole` (domyślny dla jednorodnego ośrodka otaczającego):
        Rozkład E_tot = E_dip + E_sc, gdzie E_dip jest dokładnym analitycznym polem
        dipola punktowego w jednorodnym ośrodku eps_bg. Ponieważ dipol leży poza
        metalem (h > 0), prawa strona w metalu jest całkowicie gładka, a E_sc w punkcie
        dipola jest pozbawione osobliwości 1/r^3! Pozwala ponadto wielokrotnie użyć
        tej samej faktoryzacji macierzy sztywności dla całego skanu odległości h!
     b) `regularized_current` (dla ośrodków niejednorodnych, np. podłoże Si + spacer SiO2):
        Bezpośrednie równanie na pole całkowite E_tot ze zregularyzowanym źródłem
        prądowym Gaussa J(r) = -i*omega*p * g_sigma(r - r_d).

Konwencja czasowa: exp(-i*omega*t), Im(eps_r) >= 0, Im(alpha_PML) > 0.
Wszystkie współrzędne wewnętrzne siatki są w nanometrach [nm], k0_nm = 2*pi/lambda_nm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Literal, Optional

import ngsolve as ngs
import numpy as np

from .geometry import MeshBundle

ExcitationType = Literal["plane_wave", "dipole"]
Polarization = Literal["L", "T"]
SolverType = Literal["sparsecholesky", "umfpack", "gmres"]


@dataclass
class FactorizedSystem:
    """Zbuforowana faktoryzacja operatora Helmholtza do wielokrotnego rozwiązywania RHS."""

    fes: ngs.HCurl
    a_form: ngs.BilinearForm
    inv: object
    wavelength_nm: float
    k0_nm: float
    eps_metal: complex
    eps_bg: float
    eps_substrate: Optional[complex]
    excitation: ExcitationType
    polarization: Polarization
    dirichlet_bnds: str
    eliminate_internal: bool
    ndof: int
    ndof_free: int
    assemble_time_s: float
    factorize_time_s: float


@dataclass
class FEMSolution:
    """Kompletny wynik pojedynczego rozwiązania 3D FEM."""

    bundle: MeshBundle
    wavelength_nm: float
    k0_nm: float
    eps_metal: complex
    eps_bg: float
    eps_substrate: Optional[complex]
    excitation: ExcitationType
    polarization: Polarization
    formulation: Literal["scattered_plane_wave", "scattered_dipole", "total_regularized_dipole"]
    order: int
    ndof: int
    ndof_free: int
    solve_time_s: float
    E_sc: Optional[ngs.GridFunction]
    E_tot_gf: Optional[ngs.GridFunction]
    E_inc_cf: Optional[ngs.CoefficientFunction]
    E_tot_cf: ngs.CoefficientFunction
    dipole_pos_nm: Optional[tuple[float, float, float]] = None
    dipole_unit_vec: Optional[tuple[float, float, float]] = None
    sigma_nm: Optional[float] = None
    meta: dict[str, object] = field(default_factory=dict)


def resolve_dirichlet_boundaries(
    bundle: MeshBundle,
    excitation: ExcitationType,
    polarization: Polarization,
) -> str:
    """
    Dobiera matematycznie dokładne warunki brzegowe PEC (Dirichlet w HCurl) i PMC
    (naturalny Neumann w HCurl) na płaszczyznach symetrii siatki.

    Zasady:
      - Fala płaska T (k || +z, E || x), `quarter_xy` (x>=0, y>=0): x=0 PEC, y=0 PMC.
      - Fala płaska L (k || +x, E || z), `quarter_yz` (y>=0, z>=0): y=0 PMC, z=0 PEC.
      - Dipol L (p || z), `quarter_xy` lub `half_x`: x=0 PMC, y=0 PMC (tylko outer PEC).
      - Dipol T (p || x), `quarter_xy`: x=0 PEC, y=0 PMC.
    """
    sym = bundle.symmetry_mode
    outer = bundle.outer_boundary

    if sym == "full":
        return outer

    if excitation == "plane_wave":
        if polarization == "T":
            if sym == "quarter_xy":
                return f"sym_x|{outer}"
            raise ValueError(
                f"Fala płaska o polaryzacji T (k||+z, E||x) wymaga symetrii 'quarter_xy' lub 'full', "
                f"otrzymano '{sym}'."
            )
        if polarization == "L":
            if sym == "quarter_yz":
                return f"sym_z|{outer}"
            raise ValueError(
                f"Fala płaska o polaryzacji L (k||+x, E||z) nie jest symetryczna względem x=0! "
                f"Użyj symetrii 'quarter_yz' (y>=0 PMC, z>=0 PEC, anchor_mode='centered') lub 'full', "
                f"otrzymano '{sym}'."
            )

    if excitation == "dipole":
        if polarization == "L":
            if sym in ("quarter_xy", "half_x"):
                return outer  # Oba brzegi symetrii są PMC (naturalny warunek w HCurl)
            raise ValueError(
                f"Dipol podłużny L (p||z) wymaga symetrii 'quarter_xy', 'half_x' lub 'full', "
                f"otrzymano '{sym}'."
            )
        if polarization == "T":
            if sym == "quarter_xy":
                return f"sym_x|{outer}"
            raise ValueError(
                f"Dipol poprzeczny T (p||x) wymaga symetrii 'quarter_xy' lub 'full', "
                f"otrzymano '{sym}'."
            )

    raise ValueError(f"Nieobsługiwana kombinacja ({sym}, {excitation}, {polarization}).")


def build_incident_plane_wave_cf(
    k0_nm: float,
    eps_bg: float,
    polarization: Polarization,
) -> ngs.CoefficientFunction:
    """
    Buduje analityczne pole padającej fali płaskiej |E_0| = 1 w konwencji exp(-i*omega*t):
      - polarization == 'T': k || +z, E_inc = exp(+i * k_bg * z) * x_hat
      - polarization == 'L': k || +x, E_inc = exp(+i * k_bg * x) * z_hat
    """
    k_bg = k0_nm * float(np.sqrt(eps_bg))
    if polarization == "T":
        return ngs.CF((ngs.exp(1j * k_bg * ngs.z), 0.0, 0.0))
    if polarization == "L":
        return ngs.CF((0.0, 0.0, ngs.exp(1j * k_bg * ngs.x)))
    raise ValueError(f"Polaryzacja musi wynosić 'L' lub 'T', otrzymano '{polarization}'.")


def build_analytic_dipole_field_cf(
    k0_nm: float,
    eps_bg: float,
    dipole_pos_nm: tuple[float, float, float],
    polarization: Polarization,
) -> tuple[ngs.CoefficientFunction, tuple[float, float, float]]:
    """
    Buduje dokładne analityczne pole elektryczne dipola punktowego w jednorodnym
    ośrodku o przenikalności eps_bg (jednostki znormalizowane bez czynnika 1/(4*pi*eps0*eps_bg)):

        E_dip_tilde(r) = (exp(+i*k*R) / R^3) * [
            (3 - 3i*k*R - (k*R)^2) * (p_hat . R_hat) * R_hat
            - (1 - i*k*R - (k*R)^2) * p_hat
        ]

    W tych jednostkach:
      - F_tot = 1 + (3 / (2 * k_bg^3)) * Im[ p_hat . E_sc_tilde(r_d) ]
              = 1 + (3 / (8*pi*eps_bg*k_bg^3)) * Im[ int_metal (eps_m - eps_bg) E_dip_tilde . E_tot_tilde dV ]
      - F_abs = (3 / (8*pi*eps_bg*k_bg^3)) * Im(eps_m) * int_metal |E_tot_tilde|^2 dV
    """
    k_bg = k0_nm * float(np.sqrt(eps_bg))
    xd, yd, zd = (float(c) for c in dipole_pos_nm)
    rx = ngs.x - xd
    ry = ngs.y - yd
    rz = ngs.z - zd
    R2 = rx * rx + ry * ry + rz * rz
    R = ngs.sqrt(R2)
    kR = k_bg * R
    pref = ngs.exp(1j * kR) / (R2 * R)
    c1 = 3.0 - 3.0j * kR - (kR * kR)
    c2 = 1.0 - 1.0j * kR - (kR * kR)

    if polarization == "L":
        p_hat = (0.0, 0.0, 1.0)
        pdotR_over_R2 = rz / R2
        cf = pref * ngs.CF((
            c1 * rx * pdotR_over_R2,
            c1 * ry * pdotR_over_R2,
            c1 * rz * pdotR_over_R2 - c2,
        ))
    elif polarization == "T":
        p_hat = (1.0, 0.0, 0.0)
        pdotR_over_R2 = rx / R2
        cf = pref * ngs.CF((
            c1 * rx * pdotR_over_R2 - c2,
            c1 * ry * pdotR_over_R2,
            c1 * rz * pdotR_over_R2,
        ))
    else:
        raise ValueError(f"Polaryzacja musi wynosić 'L' lub 'T', otrzymano '{polarization}'.")

    return cf, p_hat


def eval_analytic_dipole_field_np(
    point_nm: tuple[float, float, float],
    dipole_pos_nm: tuple[float, float, float],
    k0_nm: float,
    eps_bg: float,
    polarization: Polarization,
) -> np.ndarray:
    """Ewaluacja numeryczna (NumPy) znormalizowanego analitycznego pola dipola w punkcie r."""
    k_bg = k0_nm * float(np.sqrt(eps_bg))
    r_vec = np.asarray(point_nm, dtype=float) - np.asarray(dipole_pos_nm, dtype=float)
    R = float(np.linalg.norm(r_vec))
    if R <= 1e-12:
        raise ValueError("Nie można ewaluować pola E_dip w samym punkcie osobliwym dipola.")
    r_hat = r_vec / R
    p_hat = np.array([0.0, 0.0, 1.0]) if polarization == "L" else np.array([1.0, 0.0, 0.0])
    kR = k_bg * R
    pref = np.exp(1j * kR) / (R**3)
    c1 = 3.0 - 3.0j * kR - (kR**2)
    c2 = 1.0 - 1.0j * kR - (kR**2)
    return pref * (c1 * float(np.dot(p_hat, r_hat)) * r_hat - c2 * p_hat)


class PlasmonicFEMSolver:
    """
    Główny solver 3D FEM (NGSolve `HCurl`) dla nanoplazmoniki i sprzężenia emiterów.

    Parametry
    ---------
    bundle : MeshBundle
        Siatka 3D z metadanymi geometrii i nałożoną warstwą PML.
    order : int
        Rząd elementów brzegowych Nédéleca (`order=2` domyślnie, `order=3` dla wysokiej precyzji).
    solver_type : {'sparsecholesky', 'umfpack', 'gmres'}
        Algorytm rozwiązywania układu liniowego. Domyślny `sparsecholesky` wykorzystuje
        zespoloną symetrię (LDL^T) formy biliniowej, oszczędzając ~2x RAM i czas vs LU.
    eliminate_internal : bool
        Kondensacja statyczna wewnętrznych stopni swobody (Schur complement) — znacząco
        redukuje rozmiar faktoryzacji bez żadnej utraty dokładności.
    """

    def __init__(
        self,
        bundle: MeshBundle,
        order: int = 2,
        solver_type: SolverType = "sparsecholesky",
        eliminate_internal: bool = True,
    ) -> None:
        if order < 1:
            raise ValueError("Rząd elementów HCurl musi wynosić >= 1.")
        self.bundle = bundle
        self.order = int(order)
        self.solver_type = solver_type
        self.eliminate_internal = bool(eliminate_internal) and (solver_type != "gmres")

    def _build_eps_cf(
        self,
        eps_metal: complex,
        eps_bg: float,
        eps_substrate: Optional[complex] = None,
    ) -> ngs.CoefficientFunction:
        """Tworzy funkcję kawałkami stałą eps_r(x, y, z) dla wszystkich podobszarów siatki."""
        mat_map: dict[str, complex] = {m: complex(eps_metal) for m in self.bundle.sphere_materials}
        if self.bundle.has_substrate:
            if eps_substrate is None:
                raise ValueError("Siatka zawiera podłoże — wymagany parametr `eps_substrate`.")
            for sub_mat in ("substrate_near", "substrate", "pml_sub"):
                mat_map[sub_mat] = complex(eps_substrate)
        return self.bundle.mesh.MaterialCF(mat_map, default=complex(eps_bg))

    def _metal_domain(self) -> ngs.Region:
        """Zwraca obszar (Region) obejmujący wszystkie sfery metaliczne w siatce."""
        pattern = "|".join(self.bundle.sphere_materials)
        return self.bundle.mesh.Materials(pattern)

    def _solve_linear_rhs(
        self,
        fact: FactorizedSystem,
        f_form: ngs.LinearForm,
    ) -> ngs.GridFunction:
        """Rozwiązuje zbuforowany układ A * u = f z uwzględnieniem kondensacji statycznej."""
        gfu = ngs.GridFunction(fact.fes)
        rhs = f_form.vec.CreateVector()
        rhs.data = f_form.vec

        if self.solver_type == "gmres":
            from ngsolve.krylovspace import GMRes

            GMRes(
                A=fact.a_form.mat,
                b=rhs,
                pre=fact.inv,
                x=gfu.vec,
                tol=1e-7,
                maxsteps=600,
                printrates=False,
            )
            return gfu

        if fact.eliminate_internal:
            rhs.data += fact.a_form.harmonic_extension_trans * rhs
            gfu.vec.data = fact.inv * rhs
            gfu.vec.data += fact.a_form.harmonic_extension * gfu.vec
            gfu.vec.data += fact.a_form.inner_solve * f_form.vec
        else:
            gfu.vec.data = fact.inv * rhs
        return gfu

    def assemble_and_factorize(
        self,
        wavelength_nm: float,
        eps_metal: complex,
        eps_bg: float = 1.0,
        excitation: ExcitationType = "plane_wave",
        polarization: Polarization = "T",
        eps_substrate: Optional[complex] = None,
    ) -> FactorizedSystem:
        """
        Buduje przestrzeń HCurl, asembluje zespoloną symetryczną formę biliniową Helmholtza
        oraz faktoryzuje macierz sztywności (gotową do wielokrotnego użycia przy skanie h).
        """
        if complex(eps_metal).imag < -1e-12:
            raise ValueError(
                f"Naruszenie konwencji exp(-i*omega*t): Im(eps_metal) = {complex(eps_metal).imag} < 0."
            )
        k0_nm = float(2.0 * np.pi / wavelength_nm)
        dirichlet = resolve_dirichlet_boundaries(self.bundle, excitation, polarization)

        t0 = time.perf_counter()
        fes = ngs.HCurl(self.bundle.mesh, order=self.order, complex=True, dirichlet=dirichlet)
        u, v = fes.TnT()
        eps_cf = self._build_eps_cf(eps_metal, eps_bg, eps_substrate)

        a_form = ngs.BilinearForm(
            fes,
            symmetric=True,
            eliminate_internal=self.eliminate_internal,
        )
        a_form += (ngs.curl(u) * ngs.curl(v) - (k0_nm**2) * eps_cf * (u * v)) * ngs.dx

        if self.solver_type == "gmres":
            pre = ngs.Preconditioner(a_form, "bddc")
            a_form.Assemble()
            t1 = time.perf_counter()
            inv = pre
            t2 = time.perf_counter()
        else:
            a_form.Assemble()
            t1 = time.perf_counter()
            free_dofs = fes.FreeDofs(coupling=self.eliminate_internal)
            inv = a_form.mat.Inverse(free_dofs, inverse=self.solver_type)
            t2 = time.perf_counter()

        return FactorizedSystem(
            fes=fes,
            a_form=a_form,
            inv=inv,
            wavelength_nm=float(wavelength_nm),
            k0_nm=k0_nm,
            eps_metal=complex(eps_metal),
            eps_bg=float(eps_bg),
            eps_substrate=complex(eps_substrate) if eps_substrate is not None else None,
            excitation=excitation,
            polarization=polarization,
            dirichlet_bnds=dirichlet,
            eliminate_internal=self.eliminate_internal,
            ndof=int(fes.ndof),
            ndof_free=int(sum(fes.FreeDofs(coupling=self.eliminate_internal))),
            assemble_time_s=t1 - t0,
            factorize_time_s=t2 - t1,
        )

    def solve_plane_wave(
        self,
        wavelength_nm: float,
        eps_metal: complex,
        eps_bg: float = 1.0,
        polarization: Polarization = "T",
        factorized: Optional[FactorizedSystem] = None,
    ) -> FEMSolution:
        """
        Rozwiązuje zagadnienie rozpraszania fali płaskiej w sformułowaniu pola rozproszonego:
            curl(curl(E_sc)) - k0^2 * eps_r * E_sc = k0^2 * (eps_r - eps_bg) * E_inc.
        """
        t_start = time.perf_counter()
        fact = factorized or self.assemble_and_factorize(
            wavelength_nm=wavelength_nm,
            eps_metal=eps_metal,
            eps_bg=eps_bg,
            excitation="plane_wave",
            polarization=polarization,
        )
        E_inc = build_incident_plane_wave_cf(fact.k0_nm, fact.eps_bg, polarization)
        v = fact.fes.TestFunction()
        f_form = ngs.LinearForm(fact.fes)
        f_form += (
            (fact.k0_nm**2)
            * (fact.eps_metal - fact.eps_bg)
            * (E_inc * v)
            * ngs.dx(definedon=self._metal_domain())
        )
        f_form.Assemble()

        E_sc = self._solve_linear_rhs(fact, f_form)
        elapsed = time.perf_counter() - t_start

        return FEMSolution(
            bundle=self.bundle,
            wavelength_nm=fact.wavelength_nm,
            k0_nm=fact.k0_nm,
            eps_metal=fact.eps_metal,
            eps_bg=fact.eps_bg,
            eps_substrate=None,
            excitation="plane_wave",
            polarization=polarization,
            formulation="scattered_plane_wave",
            order=self.order,
            ndof=fact.ndof,
            ndof_free=fact.ndof_free,
            solve_time_s=elapsed,
            E_sc=E_sc,
            E_tot_gf=None,
            E_inc_cf=E_inc,
            E_tot_cf=E_inc + E_sc,
        )

    def solve_dipole_scattered(
        self,
        wavelength_nm: float,
        eps_metal: complex,
        dipole_pos_nm: tuple[float, float, float],
        eps_bg: float = 1.0,
        polarization: Polarization = "L",
        factorized: Optional[FactorizedSystem] = None,
    ) -> FEMSolution:
        """
        Rozwiązuje pobudzenie lokalnym dipolem elektrycznym metodą pola rozproszonego
        (analityczne E_dip w ośrodku jednorodnym eps_bg + numeryczne gładkie E_sc).

        Uwaga: przy skanowaniu wielu odległości emitera h na tej samej długości fali
        należy przekazać zbuforowany obiekt `factorized`, skracając czas każdego punktu
        z kilku sekund do ~20 ms!
        """
        if self.bundle.has_substrate:
            raise ValueError(
                "Metoda `solve_dipole_scattered` zakłada jednorodny ośrodek tła eps_bg. "
                "Dla geometrii z podłożem użyj `solve_dipole_regularized`."
            )
        t_start = time.perf_counter()
        fact = factorized or self.assemble_and_factorize(
            wavelength_nm=wavelength_nm,
            eps_metal=eps_metal,
            eps_bg=eps_bg,
            excitation="dipole",
            polarization=polarization,
        )
        E_dip, p_hat = build_analytic_dipole_field_cf(
            fact.k0_nm, fact.eps_bg, dipole_pos_nm, polarization
        )
        v = fact.fes.TestFunction()
        f_form = ngs.LinearForm(fact.fes)
        # Podwyższony rząd kwadratury (bonus_intorder=2) dokładnie całkuje stromy gradient 1/R^3
        # przy bardzo małych odległościach emitera h = 2..4 nm od powierzchni sfery!
        f_form += (
            (fact.k0_nm**2)
            * (fact.eps_metal - fact.eps_bg)
            * (E_dip * v)
            * ngs.dx(definedon=self._metal_domain(), bonus_intorder=2)
        )
        f_form.Assemble()

        E_sc = self._solve_linear_rhs(fact, f_form)
        elapsed = time.perf_counter() - t_start

        return FEMSolution(
            bundle=self.bundle,
            wavelength_nm=fact.wavelength_nm,
            k0_nm=fact.k0_nm,
            eps_metal=fact.eps_metal,
            eps_bg=fact.eps_bg,
            eps_substrate=None,
            excitation="dipole",
            polarization=polarization,
            formulation="scattered_dipole",
            order=self.order,
            ndof=fact.ndof,
            ndof_free=fact.ndof_free,
            solve_time_s=elapsed,
            E_sc=E_sc,
            E_tot_gf=None,
            E_inc_cf=E_dip,
            E_tot_cf=E_dip + E_sc,
            dipole_pos_nm=tuple(float(c) for c in dipole_pos_nm),
            dipole_unit_vec=p_hat,
        )

    def get_regularized_source_materials(self) -> list[str]:
        """
        Zwraca listę nazw domen bliskiego pola dielektryka (np. `host_near`, `air_near`),
        w których całkowane jest zregularyzowane źródło prądowe Gaussa.
        Jawnie wyklucza domeny podłoża (np. `substrate_near`), aby źródło nie wnikało do Si.
        """
        return [
            m
            for m in self.bundle.mesh.GetMaterials()
            if ("near" in m) and ("substrate" not in m)
        ]

    def solve_dipole_regularized(
        self,
        wavelength_nm: float,
        eps_metal: complex,
        dipole_pos_nm: tuple[float, float, float],
        eps_bg: float = 1.0,
        polarization: Polarization = "L",
        eps_substrate: Optional[complex] = None,
        sigma_nm: float = 2.5,
        factorized: Optional[FactorizedSystem] = None,
    ) -> FEMSolution:
        """
        Rozwiązuje bezpośrednie równanie na pole całkowite E_tot ze zregularyzowanym
        źródłem prądowym dipola (rozkład Gaussa o szerokości `sigma_nm`).
        Działa dla dowolnego niejednorodnego tła, w tym podłoża Si + spaceru SiO2 (K6).
        """
        t_start = time.perf_counter()
        fact = factorized or self.assemble_and_factorize(
            wavelength_nm=wavelength_nm,
            eps_metal=eps_metal,
            eps_bg=eps_bg,
            excitation="dipole",
            polarization=polarization,
            eps_substrate=eps_substrate,
        )
        xd, yd, zd = (float(c) for c in dipole_pos_nm)
        p_hat = (0.0, 0.0, 1.0) if polarization == "L" else (1.0, 0.0, 0.0)
        p_cf = ngs.CF(p_hat)

        r2 = (ngs.x - xd) ** 2 + (ngs.y - yd) ** 2 + (ngs.z - zd) ** 2
        norm_g = 1.0 / ((2.0 * np.pi * sigma_nm**2) ** 1.5)
        gauss_cf = norm_g * ngs.exp(-r2 / (2.0 * sigma_nm**2))

        v = fact.fes.TestFunction()
        f_form = ngs.LinearForm(fact.fes)
        # W jednostkach znormalizowanych: curl(curl(E)) - k0^2*eps*E = k0^2 * p_hat * g_sigma(r)
        # Całkowanie wyłącznie w strefie host_near/air_near (z jawnym wykluczeniem substrate_near!)
        src_mats = self.get_regularized_source_materials()
        if src_mats:
            src_dom = self.bundle.mesh.Materials("|".join(src_mats))
            f_form += (fact.k0_nm**2) * gauss_cf * (p_cf * v) * ngs.dx(definedon=src_dom, bonus_intorder=2)
        else:
            f_form += (fact.k0_nm**2) * gauss_cf * (p_cf * v) * ngs.dx(bonus_intorder=2)
        f_form.Assemble()

        E_tot = self._solve_linear_rhs(fact, f_form)
        elapsed = time.perf_counter() - t_start

        return FEMSolution(
            bundle=self.bundle,
            wavelength_nm=fact.wavelength_nm,
            k0_nm=fact.k0_nm,
            eps_metal=fact.eps_metal,
            eps_bg=fact.eps_bg,
            eps_substrate=fact.eps_substrate,
            excitation="dipole",
            polarization=polarization,
            formulation="total_regularized_dipole",
            order=self.order,
            ndof=fact.ndof,
            ndof_free=fact.ndof_free,
            solve_time_s=elapsed,
            E_sc=None,
            E_tot_gf=E_tot,
            E_inc_cf=None,
            E_tot_cf=E_tot,
            dipole_pos_nm=tuple(float(c) for c in dipole_pos_nm),
            dipole_unit_vec=p_hat,
            sigma_nm=float(sigma_nm),
        )
