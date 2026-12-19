"""Photochemical kinetics grid for the Patchwork planets.

    photochem-python photochem_grid.py --prepare --all     # login node (internet)
    photochem-python photochem_grid.py TOI_270_d           # one planet, whole grid
    photochem-python photochem_grid.py --all --list        # the grid, nothing run

Runs Photochem (Wogan et al. 2025; conda-forge, so on Fir it lives in an
Apptainer image, scripts/platon/photochem-python) inside
photochem_grid.sbatch, one array task per planet. Each grid point is one
1D thermochemical-photochemical kinetics model with vertical transport,
integrated to steady state, saved with the chemical-equilibrium
abundances on the same pressure-temperature profile. Nothing here needs
PLATON: photochem_spectra.py turns the profiles into G395H spectra with
PLATON's opacities and fits them to the data.

The model, per planet (planet_params_v17.csv) and grid point:

- Network: Photochem's H/He/N/O/C/S network (zahnle_earth, reaction
  particles removed as in Photochem's gas-giant tutorial; condensation of
  H2O kept, which matters for the T_eq < 400 K planets).
- Temperature: Guillot (2010) global-average profile (gamma = 0.4,
  kappa_IR = 0.01 cm^2/g above 1 bar, rising linearly with pressure below
  it like collision-induced absorption) with a dry adiabat
  (dlnT/dlnP = 2/7) wherever the radiative gradient is steeper. The
  interior temperature T_int sets how deep the radiative-convective
  boundary lies, hence the temperature at the CH4-CO quench level.
- Vertical mixing: constant K_zz (grid).
- Stellar UV: MUSCLES (France et al. 2016; Behr et al. 2023) for GJ 1214,
  L 98-59 and GJ 357 (= L 678-39); for every other host the MUSCLES star
  closest in T_eff. Scaled to the planet's T_eq (zero albedo, full
  redistribution, the T_eq used everywhere in Patchwork). Zenith angle 83
  deg with no diurnal factor (Tsai et al. 2023).
- Elemental abundances: Photochem's solar reference times 10^logZ; C/O
  relative to solar (CtoO = 1 is solar).

Grid (defaults; --logZ/--logkzz/--tint override):
    logZ        0, 1, 1.5, 2, 2.5, 3        (x solar)
    log K_zz    7, 9, 11                    (cm^2/s)
    T_int       100, 300                    (K)
    UV          on everywhere; also off at log K_zz = 9 ("transport only":
                quenching without photolysis, separating the two)

Outputs: <out>/<slug>/<model id>.npz with pressure_bar, temperature,
Kzz, species, mix (steady state), mix_eq (equilibrium on the same grid),
mu, mu_eq, converged and the grid parameters, plus <out>/<slug>/grid.json.
--prepare writes the reaction network to <out>/network/ and each planet's
stellar spectrum to <out>/stellar/<slug>.txt (+ .json naming the MUSCLES
star); compute nodes have no internet, so run it on a login node first.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_PARAMS = HERE.parent / "patchwork" / "planet_params_v17.csv"
DEFAULT_OUT = Path.home() / "scratch" / "photochem"
DEFAULT_PLATON = Path.home() / "scratch" / "platon"

LOGZ_GRID = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0)
LOGKZZ_GRID = (7.0, 9.0, 11.0)
TINT_GRID = (100.0, 300.0)
LOGKZZ_NO_UV = 9.0
ATOMS = ["H", "He", "N", "O", "C", "S"]
ZENITH_DEG = 83.0
NO_UV_SCALE = 1e-12          # photon_scale_factor for "UV off"
P_BOTTOMS_BAR = (1e3, 1e4, 1e5)  # deeper only if the quench level needs it
P_TOP_BAR, N_CLIMATE = 1e-8, 200
GRAD_AD = 2.0 / 7.0
KAPPA_IR = 1e-3              # m^2/kg = 0.01 cm^2/g
P_KAPPA_BAR = 1.0
GAMMA = 0.4
T_MIN = 100.0                # PLATON's opacity grid starts at 100 K
MAX_SECONDS = 1800.0         # per model; unconverged models are saved, flagged

# Patchwork host -> MUSCLES star where the host itself was observed
MUSCLES_HOSTS = {"GJ 1214": "GJ1214", "L 98-59": "L-98-59", "GJ 357": "L-678-39"}

R_SUN, AU, R_EARTH, M_EARTH, G_SI = 6.957e8, 1.495978707e11, 6.371e6, 5.972e24, 6.674e-11


# ----------------------------------------------------------------------
# Planet, grid
# ----------------------------------------------------------------------
def slugify(name):
    return name.replace(" ", "_").replace("-", "_").replace(".", "_")


def read_params(params_csv):
    import csv
    with open(params_csv) as f:
        return {slugify(r["pl_name"]): r for r in csv.DictReader(f)}


def host_name(pl_name):
    """'TOI-270 d' -> 'TOI-270'; 'TOI-836.01' -> 'TOI-836'."""
    if "." in pl_name.split()[-1] and " " not in pl_name:
        return pl_name.split(".")[0]
    return pl_name.rsplit(" ", 1)[0]


class Planet:
    def __init__(self, row):
        self.name = row["pl_name"]
        self.slug = slugify(self.name)
        self.host = host_name(self.name)
        self.Rp = float(row["rp_rearth"]) * R_EARTH
        self.Mp = float(row["mp_mearth"]) * M_EARTH
        self.Rs = float(row["rstar_rsun"]) * R_SUN
        self.Teff = float(row["teff_k"])
        self.a = float(row["a_au"]) * AU
        self.Teq = self.Teff * np.sqrt(self.Rs / (2.0 * self.a))
        self.g = G_SI * self.Mp / self.Rp ** 2


def model_id(logZ, logKzz, Tint, uv):
    return f"Z{logZ:+.1f}_K{logKzz:.1f}_T{Tint:.0f}" + ("" if uv else "_noUV")


def grid_points(logZs=LOGZ_GRID, logKzzs=LOGKZZ_GRID, Tints=TINT_GRID,
                logkzz_no_uv=LOGKZZ_NO_UV):
    pts = [dict(logZ=z, logKzz=k, Tint=t, uv=True)
           for z in logZs for k in logKzzs for t in Tints]
    if logkzz_no_uv is not None:
        pts += [dict(logZ=z, logKzz=logkzz_no_uv, Tint=t, uv=False)
                for z in logZs for t in Tints]
    for p in pts:
        p["id"] = model_id(p["logZ"], p["logKzz"], p["Tint"], p["uv"])
    return pts


# ----------------------------------------------------------------------
# Temperature profile
# ----------------------------------------------------------------------
def optical_depth(P_pa, g, kappa0=KAPPA_IR, P_kappa=P_KAPPA_BAR * 1e5):
    """IR optical depth for kappa = kappa0 * max(1, P / P_kappa)."""
    P = np.asarray(P_pa, float)
    deep = P_kappa + (P ** 2 - P_kappa ** 2) / (2.0 * P_kappa)
    return kappa0 / g * np.where(P < P_kappa, P, deep)


def guillot_rc_profile(P_bar, Teq, g, Tint, gamma=GAMMA, grad_ad=GRAD_AD):
    """Guillot (2010) Eq. 49 (f = 1/4) on the optical depth above, with a
    convective adjustment: marching down, dlnT/dlnP never exceeds grad_ad.

    Returns (T, P_rcb_bar): the temperature at each P_bar and the pressure
    where the profile first becomes adiabatic (np.inf if it never does)."""
    P_bar = np.asarray(P_bar, float)
    order = np.argsort(P_bar)
    P = P_bar[order]
    tau = optical_depth(P * 1e5, g)
    s3 = np.sqrt(3.0)
    irr = Teq ** 4 * (2.0 / 3.0 + 1.0 / (gamma * s3)
                      + (gamma / s3 - 1.0 / (gamma * s3)) * np.exp(-gamma * tau * s3))
    T = (0.75 * Tint ** 4 * (2.0 / 3.0 + tau) + 0.75 * irr) ** 0.25
    P_rcb = np.inf
    for i in range(1, len(P)):
        T_ad = T[i - 1] * (P[i] / P[i - 1]) ** grad_ad
        if T[i] > T_ad:
            if not np.isfinite(P_rcb):
                P_rcb = float(P[i - 1])
            T[i] = T_ad
    out = np.empty_like(T)
    out[order] = np.maximum(T, T_MIN)
    return out, P_rcb


def climate_inputs(pl, Tint, logKzz, P_bottom_bar=P_BOTTOMS_BAR[0]):
    """P (dyn/cm^2, decreasing), T, Kzz for Photochem's climate grid."""
    n = int(N_CLIMATE * np.log10(P_bottom_bar / P_TOP_BAR) / 11.0)
    P_bar = np.logspace(np.log10(P_bottom_bar), np.log10(P_TOP_BAR), n)
    T, P_rcb = guillot_rc_profile(P_bar, pl.Teq, pl.g, Tint)
    Kzz = np.full_like(P_bar, 10.0 ** logKzz)
    return P_bar * 1e6, T, Kzz, P_rcb


# ----------------------------------------------------------------------
# Preparation (login node)
# ----------------------------------------------------------------------
def network_files(out):
    d = Path(out) / "network"
    return d / "photochem_rxns.yaml", d / "photochem_thermo.yaml"


MAST_ALIASES = {"L-98-59": "L 98-59", "L-678-39": "GJ 357"}  # names MAST resolves


def _patch_muscles_download(stars):
    """Photochem queries MAST by the MUSCLES name, which MAST's resolver
    cannot place for L-98-59 and L-678-39: query by a resolvable alias,
    still matching the MUSCLES file name."""
    original = stars.download_muscles_spectrum

    def download(star_name, verbose):
        if star_name not in MAST_ALIASES:
            return original(star_name, verbose)
        import tempfile
        from urllib.parse import quote
        import requests
        from astropy.io import fits
        from astroquery.mast import Observations
        obs = Observations.query_criteria(provenance_name="muscles",
                                          objectname=MAST_ALIASES[star_name])
        prods = Observations.get_product_list(obs)
        tag = "_" + star_name.lower() + "_"
        hit = [p for p in prods if "adapt-const-res-sed" in p["productFilename"]
               and tag in p["productFilename"]]
        if not hit:
            raise ValueError("No MUSCLES spectrum was found for " + star_name)
        url = (Observations._portal_api_connection.MAST_DOWNLOAD_URL + "?uri="
               + quote(hit[0]["dataURI"], safe=":/"))
        resp = requests.get(url)
        resp.raise_for_status()
        with tempfile.TemporaryFile() as f:
            f.write(resp.content)
            data = fits.getdata(f)
        wv, idx = np.unique(data["WAVELENGTH"] / 10, return_index=True)   # nm
        return wv, (data["FLUX"] * 1e1 * 1e-7 * 1e3 * 1e4)[idx]          # mW/m^2/nm
    stars.download_muscles_spectrum = download


def prepare(planets, out):
    from photochem.utils import stars, zahnle_rx_and_thermo_files
    _patch_muscles_download(stars)
    rx, th = network_files(out)
    rx.parent.mkdir(parents=True, exist_ok=True)
    if not rx.exists():
        zahnle_rx_and_thermo_files(atoms_names=ATOMS, rxns_filename=str(rx),
                                   thermo_filename=str(th),
                                   remove_reaction_particles=True)
        print("network:", rx)
    sdir = Path(out) / "stellar"
    sdir.mkdir(parents=True, exist_ok=True)
    for pl in planets:
        f = sdir / f"{pl.slug}.txt"
        if f.exists():
            continue
        # The host itself if MUSCLES observed it, then MUSCLES stars by
        # T_eff distance; MAST cannot resolve every MUSCLES name (L-678-39).
        table = {k: v for k, v in stars.MUSCLES_STARS.items() if v.get("st_teff")}
        order = sorted(table, key=lambda k: abs(table[k]["st_teff"] - pl.Teff))
        if pl.host in MUSCLES_HOSTS:
            order.insert(0, MUSCLES_HOSTS[pl.host])
        failed = []
        for star in order:
            try:
                stars.muscles_spectrum(star, outputfile=str(f), Teq=float(pl.Teq), verbose=False)
                break
            except Exception as exc:
                failed.append(f"{star}: {type(exc).__name__}")
        else:
            sys.exit(f"{pl.slug}: no MUSCLES spectrum could be downloaded")
        how = ("host observed by MUSCLES" if star == MUSCLES_HOSTS.get(pl.host)
               else f"closest MUSCLES T_eff ({table[star]['st_teff']:.0f} K)")
        meta = dict(planet=pl.name, host=pl.host, host_Teff=pl.Teff, Teq=pl.Teq,
                    muscles_star=star, choice=how, failed=failed)
        (sdir / f"{pl.slug}.json").write_text(json.dumps(meta, indent=1))
        print(f"{pl.slug}: {star} ({how})")


# ----------------------------------------------------------------------
# One model
# ----------------------------------------------------------------------
def run_model(pl, point, out, force=False, max_seconds=MAX_SECONDS):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    dest = Path(out) / pl.slug / f"{point['id']}.npz"
    if dest.exists() and not force:
        return dict(id=point["id"], status="exists")
    from photochem.extensions import EvoAtmosphereGasGiant
    rx, th = network_files(out)
    stellar = Path(out) / "stellar" / f"{pl.slug}.txt"
    if not (rx.exists() and stellar.exists()):
        return dict(id=point["id"], status="not prepared: run --prepare on a login node")
    t0 = time.time()
    pc = EvoAtmosphereGasGiant(
        str(rx), str(stellar), pl.Mp * 1e3, pl.Rp * 1e2,
        photon_scale_factor=1.0 if point["uv"] else NO_UV_SCALE,
        solar_zenith_angle=ZENITH_DEG, thermo_file=str(th))
    pc.gdat.verbose = False
    pc.var.diurnal_fac = 1.0
    # Photochem puts its lower boundary 5x below the deepest quench level;
    # cold planets with weak mixing quench at hundreds of bar.
    for P_bottom in P_BOTTOMS_BAR:
        P_in, T_in, K_in, P_rcb = climate_inputs(pl, point["Tint"], point["logKzz"], P_bottom)
        try:
            pc.initialize_to_climate_equilibrium_PT(P_in, T_in, K_in, 10.0 ** point["logZ"], 1.0)
            break
        except ValueError as exc:
            if "deeply enough" not in str(exc) or P_bottom == P_BOTTOMS_BAR[-1]:
                raise
    converged = give_up = False
    pc.initialize_robust_stepper(pc.wrk.usol)
    try:
        while not (converged or give_up) and time.time() - t0 < max_seconds:
            give_up, converged = pc.robust_step()
    finally:
        pc.destroy_stepper()
    sol = pc.return_atmosphere()
    eq = pc.return_atmosphere(equilibrium=True)
    names = [s for s in sol if s not in ("pressure", "temperature", "Kzz")]
    mass = dict(zip(pc.dat.species_names, pc.dat.species_mass))
    mix = np.array([sol[s] for s in names])
    mix_eq = np.array([eq.get(s, np.zeros_like(sol[s])) for s in names])
    m = np.array([mass[s] for s in names])[:, None]
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest, pressure_bar=sol["pressure"] / 1e6, temperature=sol["temperature"],
        Kzz=sol["Kzz"], species=np.array(names), mix=mix, mix_eq=mix_eq,
        mu=(mix * m).sum(0) / mix.sum(0), mu_eq=(mix_eq * m).sum(0) / mix_eq.sum(0),
        converged=converged, logZ=point["logZ"], logKzz=point["logKzz"],
        Tint=point["Tint"], uv=point["uv"], P_rcb_bar=P_rcb,
        climate_P_bar=P_in / 1e6, climate_T=T_in, seconds=time.time() - t0)
    return dict(id=point["id"], status="converged" if converged else
                ("gave up" if give_up else "time limit"), seconds=round(time.time() - t0, 1))


def _worker(args):
    row, point, out, force, max_seconds = args
    try:
        return run_model(Planet(row), point, out, force, max_seconds)
    except Exception as exc:  # keep the grid going; the failure is recorded
        return dict(id=point["id"], status=f"error: {exc!r}")


def unconverged(slug, out):
    """Grid ids of a planet's saved models that did not reach steady state."""
    ids = []
    for f in sorted((Path(out) / slug).glob("Z*.npz")):
        with np.load(f) as z:
            if not bool(z["converged"]):
                ids.append(f.stem)
    return ids


def run_planet(row, points, out, workers, force, max_seconds=MAX_SECONDS):
    import multiprocessing as mp
    pl = Planet(row)
    jobs = [(row, p, str(out), force, max_seconds) for p in points]
    if workers > 1:
        with mp.get_context("spawn").Pool(workers) as pool:
            results = pool.map(_worker, jobs, chunksize=1)
    else:
        results = [_worker(j) for j in jobs]
    d = Path(out) / pl.slug
    # a partial run (--only, --redo-unconverged) updates the record, not replaces it
    old = json.loads((d / "grid.json").read_text()) if (d / "grid.json").exists() else {}
    grid = {p["id"]: p for p in old.get("grid", [])} | {p["id"]: p for p in points}
    res = {r["id"]: r for r in old.get("results", [])} | {r["id"]: r for r in results}
    rec = dict(planet=pl.name, slug=pl.slug, Teq=pl.Teq, g=pl.g, grid=list(grid.values()),
               results=list(res.values()), network=str(network_files(out)[0]),
               stellar=json.loads((Path(out) / "stellar" / f"{pl.slug}.json").read_text())
               if (Path(out) / "stellar" / f"{pl.slug}.json").exists() else None)
    d.mkdir(parents=True, exist_ok=True)
    (d / "grid.json").write_text(json.dumps(rec, indent=1))
    for r in results:
        print(f"{pl.slug} {r['id']}: {r['status']} {r.get('seconds', '')}")
    return results


def floats(text):
    return tuple(float(x) for x in text.split(",")) if text else ()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("slugs", nargs="*")
    ap.add_argument("--all", action="store_true",
                    help="every planet with a PLATON eq run under --platon-root")
    ap.add_argument("--params", default=str(DEFAULT_PARAMS))
    ap.add_argument("--platon-root", default=str(DEFAULT_PLATON))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--prepare", action="store_true",
                    help="write the network and stellar spectra (needs internet)")
    ap.add_argument("--list", action="store_true", help="print the grid and exit")
    ap.add_argument("--logZ", default=None, help="comma list, log10 x solar")
    ap.add_argument("--logkzz", default=None, help="comma list, log10 cm^2/s")
    ap.add_argument("--tint", default=None, help="comma list, K")
    ap.add_argument("--no-uv-kzz", type=float, default=LOGKZZ_NO_UV,
                    help="log Kzz of the UV-off (transport only) runs; nan: none")
    ap.add_argument("--only", default=None, help="comma list of model ids to run")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=MAX_SECONDS,
                    help="wall-clock cap per model; past it the model is saved unconverged")
    ap.add_argument("--redo-unconverged", action="store_true",
                    help="rerun only the saved models that did not converge (with --max-seconds)")
    args = ap.parse_args()

    params = read_params(args.params)
    slugs = list(args.slugs)
    if args.all:
        slugs = sorted(p.parent.parent.name for p in Path(args.platon_root).glob("*/eq/summary.json"))
    missing = [s for s in slugs if s not in params]
    if missing:
        print("skipped, not in", args.params, ":", ", ".join(missing))
    slugs = [s for s in slugs if s in params]
    if not slugs:
        sys.exit("give slugs or --all")
    no_uv = None if np.isnan(args.no_uv_kzz) else args.no_uv_kzz
    points = grid_points(floats(args.logZ) or LOGZ_GRID, floats(args.logkzz) or LOGKZZ_GRID,
                         floats(args.tint) or TINT_GRID, no_uv)
    if args.only:
        keep = set(args.only.split(","))
        points = [p for p in points if p["id"] in keep]
    if args.list:
        for s in slugs:
            pl = Planet(params[s])
            print(f"{s}: T_eq {pl.Teq:.0f} K, g {pl.g:.1f} m/s^2, host {pl.host}")
        print(len(points), "models per planet:", ", ".join(p["id"] for p in points))
        return
    if args.prepare:
        prepare([Planet(params[s]) for s in slugs], args.out)
        return
    for s in slugs:
        pts, force = points, args.force
        if args.redo_unconverged:
            redo = set(unconverged(s, args.out))
            pts, force = [p for p in points if p["id"] in redo], True
            if not pts:
                print(f"{s}: every saved model converged")
                continue
        run_planet(params[s], pts, args.out, args.workers, force, args.max_seconds)


if __name__ == "__main__":
    main()
