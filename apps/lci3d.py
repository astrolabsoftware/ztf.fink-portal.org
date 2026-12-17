# Copyright 2026 AstroLab Software
# Author: Odysseas Xenos - Gwenaëlle Ducastel
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from fink_utils.sso.spins import func_hg1g2
from fink_utils.sso.utils import compute_light_travel_correction
from sbpy.photometry import HG1G2

_LOG = logging.getLogger(__name__)

EXE = Path(os.environ.get("FINK_LCI_DIR", "./lci")).resolve() / "software" / "convexinv"
LCI_CACHE_DIR = Path(tempfile.gettempdir()) / "fink_lci_cache_v4"
LCI_CACHE_DIR.mkdir(exist_ok=True)
LCI_CACHE_TTL = 24 * 3600  # 24 h
LCI_TIMEOUT = 1200  # seconds, for the whole convexinv -> standardtri chain

lci_cols = ["jd_ltc", "flux", "px_sun", "py_sun", "pz_sun", "px_obs", "py_obs", "pz_obs"]


# 24 h cache
def get_lci_cache(ssoid):
    """Return the cached LCI result for `ssoid`, or None if missing or older than LCI_CACHE_TTL.

    Parameters
    ----------
    ssoid : str
        Solar system object identifier.

    Returns
    -------
    dict or None
        Deserialized cache content.
    """
    f = LCI_CACHE_DIR / f"{ssoid}.json"
    try:
        if time.time() - f.stat().st_mtime < LCI_CACHE_TTL:
            return json.loads(f.read_text())
    except (OSError, ValueError):
        pass


def clean_lci_cache():
    """Delete cache files older than LCI_CACHE_TTL."""
    for f in LCI_CACHE_DIR.glob("*.json"):
        try:
            if time.time() - f.stat().st_mtime > LCI_CACHE_TTL:
                f.unlink(missing_ok=True)
        except OSError:
            pass


def save_lci_cache(ssoid, outdic):
    """Write the LCI result for `ssoid` to the cache, then purge expired entries.

    Parameters
    ----------
    ssoid : str
        Solar system object identifier.
    outdic : dict
        JSON-serializable LCI result.
    """
    try:
        (LCI_CACHE_DIR / f"{ssoid}.json").write_text(json.dumps(outdic, default=float))
    except (OSError, TypeError, ValueError) as e:
        _LOG.warning("LCI cache: cannot write file: %s", e)
    clean_lci_cache()


# Observation preparation
def _ecliptic_vec(ra, dec, dist):
    """Convert equatorial (RA, DEC) to an ecliptic cartesian vector of length `dist`.

    Parameters
    ----------
    ra, dec : array-like
        Equatorial coordinates (degrees).
    dist : array-like
        Distance (same unit as the returned vector).

    Returns
    -------
    ndarray, shape (N, 3)
        Barycentric mean ecliptic cartesian coordinates.
    """
    e = SkyCoord(ra=np.asarray(ra, float) * u.deg, dec=np.asarray(dec, float) * u.deg,
                 frame="icrs").transform_to("barycentricmeanecliptic")
    return e.cartesian.xyz.value.T * np.asarray(dist, float)[:, None]


def func_socca_g(phase, g1, g2):
    """Phase function of the HG1G2 model without the H term.

    Parameters
    ----------
    phase : array-like
        Phase angle (radians).
    g1, g2 : float
        HG1G2 parameters.

    Returns
    -------
    array-like
        Phase contribution to the magnitude.
    """
    return func_hg1g2(HG1G2._phi1(phase), HG1G2._phi2(phase), HG1G2._phi3(phase), 0, g1, g2)


def compute_contributions(df, param):
    """Compute m-H-f-g: magnitude minus distances, phase and H contributions.

    Parameters
    ----------
    df : pd.DataFrame
        Observations (cjd, cmagpsf, cfid, Dhelio, Dobs, Phase).
    param : dict
        SOCCA parameters (H_{f}, G1_{f}, G2_{f} for each filter f).

    Returns
    -------
    pd.DataFrame
        Input with the columns `jd_ltc`, `m-f` and `m-H-f-g` added.
    """
    df["jd_ltc"] = df["cjd"]
    df["m-f"] = df["cmagpsf"] - 5 * np.log10(df["Dhelio"].astype(float) * df["Dobs"].astype(float))
    for f in df["cfid"].unique():
        c = df["cfid"] == f
        pha = np.radians(df.loc[c, "Phase"].astype(float).to_numpy())
        df.loc[c, "m-H-f-g"] = (df.loc[c, "m-f"] - func_socca_g(pha, param[f"G1_{f}"], param[f"G2_{f}"])
                                - param[f"H_{f}"])
    return df


def prepare_lci_obs(pdf, socca):
    """Convert Fink observations into the input table expected by convexinv.

    Parameters
    ----------
    pdf : pd.DataFrame
        Fink observations of one object.
    socca : dict
        SOCCA parameters, used to remove H and the phase effect.

    Returns
    -------
    obsex : pd.DataFrame
        Columns `jd_ltc`, `m-H-f-g` and the Sun/observer vectors.
    jd0 : float
        Mean of `jd_ltc`.
    """
    needed = ["i:jd", "i:fid", "i:magpsf", "RA", "DEC", "RA_h", "DEC_h", "Dobs", "Dhelio", "Phase"]
    missing = [c for c in needed if c not in pdf.columns]
    if missing:
        raise ValueError(f"Missing columns for LCI: {missing}")

    obs = pdf.dropna(subset=needed)
    obs = obs[(obs["Dobs"] > 0) & (obs["Dhelio"] > 0)].copy()
    obs["i:fid"] = obs["i:fid"].astype(int)
    obs = obs[obs["i:fid"].isin([1, 2])].rename(
        columns={"i:fid": "cfid", "i:magpsf": "cmagpsf", "i:jd": "cjd_obs"}).reset_index(drop=True)
    if len(obs) < 50:
        raise ValueError("Not enough observations for LCI")

    obs["cjd"] = compute_light_travel_correction(
        obs["cjd_obs"].to_numpy(float), obs["Dobs"].to_numpy(float))

    if not all(c in obs.columns for c in ["px_ec", "py_ec", "pz_ec", "px_h_ec", "py_h_ec", "pz_h_ec"]):
        obs[["px_ec", "py_ec", "pz_ec"]] = _ecliptic_vec(obs["RA"], obs["DEC"], obs["Dobs"])
        obs[["px_h_ec", "py_h_ec", "pz_h_ec"]] = _ecliptic_vec(obs["RA_h"], obs["DEC_h"], obs["Dhelio"])
    # convexinv expects vectors pointing from the asteroid
    for a in "xyz":
        obs[f"p{a}_obs"] = -obs[f"p{a}_ec"]
        obs[f"p{a}_sun"] = -obs[f"p{a}_h_ec"]

    obsex = compute_contributions(obs, socca)
    obsex = (obsex[["jd_ltc", "m-H-f-g"] + lci_cols[2:]]
             .replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True))
    if len(obsex) < 50:
        raise ValueError("Not enough valid observations for LCI")
    return obsex, float(obsex["jd_ltc"].mean())


# DAMIT-format outputs
def read_model(path):
    """Read a standardtri `.model` file.

    Parameters
    ----------
    path : str or Path
        Path of the model file.

    Returns
    -------
    vertices : ndarray, shape (N, 3)
    faces : ndarray, shape (M, 3)
        Zero-based vertex indices.
    """
    n = int(np.loadtxt(path, max_rows=1, dtype=int)[0])
    return (np.loadtxt(path, skiprows=1, max_rows=n),
            np.loadtxt(path, skiprows=1 + n, dtype=int) - 1)


# convexinv -> minkowski -> standardtri chain
def run_lci(ssoid, obsex, socca, jd0):
    """Run the convexinv -> minkowski -> standardtri chain.

    Parameters
    ----------
    ssoid : str
        Solar system object identifier.
    obsex : pd.DataFrame
        Output of `prepare_lci_obs` (jd_ltc, m-H-f-g, px/py/pz_obs, px/py/pz_sun).
    socca : dict
        SOCCA parameters, used as the initial pole and period.
    jd0 : float
        Unused here, kept for API compatibility.

    Returns
    -------
    dict
        Shape (vertices, faces), spin parameters, pole, period and fit quality.
    """
    for name in ("convexinv", "minkowski", "standardtri"):
        if not os.access(EXE / name, os.X_OK):
            raise OSError(f"Executable not found or not executable: {EXE / name}")

    with tempfile.TemporaryDirectory(prefix=f"lci_{ssoid}_") as tmp:
        tmp = Path(tmp)
        p = {k: tmp / k for k in ("lc_in", "input", "lc_ex", "spin", "area", "poly", "model", "log")}

        # Input lightcurve: normalized flux
        obsex = obsex.copy()
        obsex["flux"] = 10 ** (-0.4 * obsex["m-H-f-g"])
        mu_flux = obsex["flux"].mean()
        if not np.isfinite(mu_flux) or mu_flux <= 0:
            raise ValueError("Invalid mean flux")
        obsex["flux"] /= mu_flux
        if not np.all(np.isfinite(obsex["flux"]) & (obsex["flux"] > 0)):
            raise ValueError("Invalid input flux")
        with open(p["lc_in"], "w") as f:
            f.write(f"1\n{len(obsex):d} 0\n")
            for row in obsex[lci_cols].itertuples(index=False):
                f.write(" ".join(repr(float(v)) for v in row) + "\n")

        # Input parameters: initial pole and period from SOCCA
        pole_ec = SkyCoord(socca["alpha0"] * u.deg, socca["delta0"] * u.deg,
                           99 * u.parsec).transform_to("barycentricmeanecliptic")
        p["input"].write_text(
            f"{pole_ec.lon.deg:.0f}\t1\tinitial lambda [deg] (0/1 - fixed/free)\n"
            f"{pole_ec.lat.deg:.0f}\t1\tinitial beta [deg] (0/1 - fixed/free)\n"
            f"{socca['period'] * 24:.6f}\t1\tinitial period [hours] (0/1 - fixed/free)\n"
            "0\t\tzero time [JD]\n0\t\tinitial rotation angle [deg]\n"
            "0.1\t\tconvexity regularization\n6 6\t\tdegree and order of spherical harmonics expansion\n"
            "8\t\tnumber of rows\n"
            "0\t0\tphase funct. param. 'a' (0/1 - fixed/free)\n"
            "1\t0\tphase funct. param. 'd' (0/1 - fixed/free)\n"
            "0\t0\tphase funct. param. 'k' (0/1 - fixed/free)\n"
            "0.1\t0\tLambert coefficient 'c' (0/1 - fixed/free)\n"
            "50\t\titeration stop condition\n")

        t0 = time.monotonic()

        def execute(name, args, src, dst):
            """Run one executable of the chain within the remaining global timeout."""
            remaining = LCI_TIMEOUT - (time.monotonic() - t0)
            if remaining <= 0:
                raise subprocess.SubprocessError("LCI timeout")
            err = tmp / f"{name}.err"
            with open(src) as fin, open(dst, "w") as fout, open(err, "w") as ferr:
                r = subprocess.run([str(EXE / name), *map(str, args)], stdin=fin,
                                   stdout=fout, stderr=ferr, timeout=remaining)
            if r.returncode != 0:
                raise subprocess.SubprocessError(
                    f"{name} failed (code {r.returncode}): {err.read_text(errors='replace').strip()[-400:]}")

        try:
            execute("convexinv", ["-v", "-o", p["area"], "-p", p["spin"], p["input"], p["lc_ex"]],
                    p["lc_in"], p["log"])
            if not p["area"].is_file() or not p["area"].stat().st_size:
                raise ValueError("Empty convexinv area file")
            if any(w.lower().lstrip("+-") in {"nan", "inf", "infinity"} for w in p["area"].read_text().split()):
                raise ValueError("Non-finite values in convexinv area file")
            execute("minkowski", [], p["area"], p["poly"])
            execute("standardtri", [], p["poly"], p["model"])
            if not p["model"].stat().st_size:
                raise subprocess.SubprocessError("Empty LCI model file")
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            # Keep the working files for debugging
            debug = Path(tempfile.mkdtemp(prefix=f"lci_debug_{ssoid}_"))
            shutil.copytree(tmp, debug, dirs_exist_ok=True)
            raise subprocess.SubprocessError(f"{exc}; diagnostic files: {debug}") from exc
        invtime = time.monotonic() - t0

        # TEMPORARY TEST: save the LCI files for a few reference asteroids (to remove)
        asteroids_test = {"624": "hektor", "1111": "reinmuthia", "76": "freia",
                          "355": "gabriella", "435": "ella"}
        if str(ssoid) in asteroids_test:
            test_dir = Path.home() / "test_damit" / asteroids_test[str(ssoid)]
            test_dir.mkdir(parents=True, exist_ok=True)
            for key in ("lc_in", "lc_ex", "model", "spin", "area", "input"):
                shutil.copy2(p[key], test_dir / f"lci_{key}")
            _LOG.info("LCI files saved in %s", test_dir)

        # Outputs
        dark_area = None
        for line in p["log"].read_text().splitlines():
            if "dark facet with area" in line:
                try:
                    dark_area = float(line.split()[-1].rstrip("%"))
                except ValueError:
                    pass

        verts, faces = read_model(p["model"])

        lci = pd.read_csv(p["lc_ex"], header=None, names=["flux"])
        if len(lci) != len(obsex):
            raise ValueError("LCI output length mismatch")
        if not np.all(np.isfinite(lci["flux"]) & (lci["flux"] > 0)):
            raise ValueError("Invalid LCI flux")
        obsex["LCI"] = (-2.5 * np.log10(lci["flux"] * mu_flux)).to_numpy()
        obsex["m-H-f-g-LCI"] = obsex["m-H-f-g"] - obsex["LCI"]

        spin_lines = p["spin"].read_text().splitlines()
        lci_lon, lci_lat, lci_per = map(float, spin_lines[0].split()[:3])
        lci_t0, lci_phi0 = map(float, spin_lines[1].split()[:2])
        _LOG.debug("LCI spin file:\n%s", p["spin"].read_text())
        _LOG.debug("LCI native epoch (JD): %s, phase (deg): %s", lci_t0, lci_phi0)

        # Bring the pole latitude back into [-90, 90]
        lci_lat = (lci_lat + 180) % 360 - 180
        if abs(lci_lat) > 90:
            lci_lat = np.sign(lci_lat) * 180 - lci_lat
            lci_lon += 180
        lci_lon %= 360
        pole_eq = SkyCoord(lci_lon * u.deg, lci_lat * u.deg, 99 * u.parsec,
                           frame="barycentricmeanecliptic").transform_to("icrs")

        return {
            "vertices": np.round(verts, 5).tolist(),
            "faces": faces.tolist(),
            "t0": float(lci_t0),
            "phi0": float(np.radians(lci_phi0)),
            "dark_area": dark_area,
            "invtime": invtime,
            "alpha0": float(pole_eq.ra.deg),
            "delta0": float(pole_eq.dec.deg),
            "lamda": float(lci_lon),
            "beta": float(lci_lat),
            "period": float(lci_per / 24),
            "n_obs": len(obsex),
            "rms": float(np.sqrt(np.mean(obsex["m-H-f-g-LCI"] ** 2))),
        }