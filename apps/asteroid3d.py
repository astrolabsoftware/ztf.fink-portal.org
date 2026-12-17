# Copyright 2026 AstroLab Software
# Author: Gwenaëlle Ducastel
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
import io
import logging
import subprocess
from functools import lru_cache

import dash_mantine_components as dmc
import numpy as np
import pandas as pd
from astropy.time import Time
from dash import Input, Output, State, ctx, dcc, html
from dash.exceptions import PreventUpdate
from dash_iconify import DashIconify
from fink_utils.sso.miriade import query_miriade
from fink_utils.sso.spins import cos_aspect_angle, rotation_phase, subobserver_longitude
from fink_utils.sso.utils import compute_light_travel_correction
from scipy.spatial.transform import Rotation

from app import app
from apps.lci3d import get_lci_cache, prepare_lci_obs, run_lci, save_lci_cache

_LOG = logging.getLogger(__name__)

TWO_PI = 2 * np.pi
SOCCA_T0 = 2459580.5  # reference epoch (JD) of the SOCCA rotation phase
LIGHT_TIME_DAY_PER_AU = 173.14463267424034  # light travel time: AU per day
OBLIQUITY = np.radians(23.4392794)  # mean obliquity of the ecliptic (J2000)


def asteroid_3d():
    """Build the layout of the 3D view (shape tabs, WebGL container and controls).

    Returns
    -------
    dash.html.Div
        Container holding the stores, the 3D canvas and its buttons.
    """
    return html.Div([
        dcc.Store(id="model-3d-params"),
        dcc.Store(id="model-3d-jd"),
        dcc.Store(id="lci-params"),
        html.Div(id="model3d-lci-dummy", style={"display": "none"}),

        html.Div([
            DashIconify(icon="tabler:alert-circle", width=20, color="#d9534f"),
            html.Span("The latest observation is selected by default. "
                      "Click on a point in the lightcurve or in the phase curve residuals to select another date."),
        ], className="model3d-instruction"),

        # Shape selector, above the 3D view
        dmc.SegmentedControl(
            id="model3d-shape-tabs", value="socca", size="xs", fullWidth=True,
            data=[{"label": "SOCCA ellipsoid", "value": "socca"},
                  {"label": "Convexshape (LCI)", "value": "lci"}],
        ),
        html.Div(id="model3d-lci-status", className="model3d-instruction"),

        # 3D view and overlaid controls
        html.Div([
            html.Div(id="model-3d", style={"width": "100%", "height": "450px"}),
            html.Div([
                dcc.Dropdown(id="model-3d-date-format", value="iso", clearable=False, searchable=False,
                             options=[{"label": "ISO", "value": "iso"},
                                      {"label": "JD", "value": "jd"},
                                      {"label": "MJD", "value": "mjd"}],
                             className="model3d-date-select"),
                html.Span(id="model-3d-date", className="model3d-date-value"),
            ], className="model3d-date-bar"),
            html.Button(DashIconify(icon="majesticons:globe-grid-line", width=23), id="model3d-coordinates-button",
                        className="model3d-coordinates-button", title="Show/hide latitude and longitude grid"),
            html.Button(DashIconify(icon="mdi:axis-arrow", width=23), id="model3d-axes-button",
                        className="model3d-axes-button", title="Show/hide asteroid axes"),
            html.Button(DashIconify(icon="tabler:hand-move", width=21), id="model3d-rotate-button",
                        className="model3d-rotate-button", title="Enable manual rotation"),
            html.Button(DashIconify(icon="mdi:play", width=23), id="model3d-play-button",
                        className="model3d-play-button", title="Play / Pause asteroid rotation"),
            html.Button(DashIconify(icon="tabler:arrows-maximize", width=19), id="model3d-fullscreen",
                        className="model3d-fullscreen", title="Fullscreen"),
            html.Button(DashIconify(icon="mdi:restore", width=19), id="model3d-reset-button",
                        className="model3d-reset-button", title="Reset view"),
            html.Button(DashIconify(icon="tabler:camera", width=19), id="model3d-save-button",
                        className="model3d-save-button", title="Save image (PNG)"),
            html.Div([html.Button("+", id="model3d-zoom-in"), html.Button("−", id="model3d-zoom-out")],
                     className="model3d-zoom-controls"),
            html.Div("Camera FoV: 25°", className="model3d-fov"),
        ], className="model3d-view"),

        # LCI diagnostics
        html.Div(id="model3d-lci-results", className="model3d-lci-results", style={"display": "none"}),

        # OBJ links
        html.Div([
            html.A("View OBJ", id="model3d-view-obj", href="#", target="_blank", className="model3d-download-link"),
            html.A("Download OBJ", id="model3d-download-obj", href="#", download="asteroid.obj",
                   className="model3d-download-link"),
        ], className="model3d-download"),
    ], className="model3d-container")


def unit(v):
    """Return `v` normalized to unit length."""
    return v / np.linalg.norm(v)


@lru_cache(maxsize=256)
def get_ephemeris_position(ssoid, jd):
    """Query Miriade for the geocentric position of an asteroid at a given date.

    Parameters
    ----------
    ssoid : str
        Solar system object identifier.
    jd : float
        Julian date.

    Returns
    -------
    ra, dec : float
        Asteroid position (degrees).
    ra_sun, dec_sun : float
        Sun position seen from the asteroid (degrees).
    d_obs : float
        Earth-asteroid distance (au), used for the light-travel-time correction.
    """
    eph = query_miriade(ident=str(ssoid), jd=[jd], observer="500", shift=0)  # 500 = geocenter
    if eph.empty:
        raise ValueError(f"No Miriade ephemerides for {ssoid} at {jd}")
    row = eph.iloc[0]
    return tuple(float(row[k]) for k in ("RA", "DEC", "RA_h", "DEC_h", "Dobs"))


def compute_orientation(alpha0, delta0, W0, W1, t0, ra, dec, jd, d_obs):
    """Compute the orientation of the asteroid as seen from Earth.

    Parameters
    ----------
    alpha0, delta0 : float
        Pole coordinates (degrees).
    W0, W1 : float
        Rotation phase at `t0` (rad) and rotation rate (rad/day).
    t0 : float
        Reference epoch (JD).
    ra, dec : float
        Asteroid position (degrees).
    jd : float
        Observation date (JD).
    d_obs : float
        Earth-asteroid distance (au).

    Returns
    -------
    aspect : float
        Aspect angle (rad).
    pole_pa : float
        Position angle of the pole (rad).
    phi : float
        Sub-observer longitude (rad), in the 3D convention.
    """
    a0, d0, ra, dec = np.radians([alpha0, delta0, ra, dec])
    ra, dec = (ra + np.pi) % TWO_PI, -dec  # reverse the line of sight (asteroid -> Earth)

    aspect = np.arccos(np.clip(cos_aspect_angle(ra, dec, a0, d0), -1, 1))
    W = rotation_phase(compute_light_travel_correction(jd, d_obs), W0, W1, t0)
    phi = (np.pi - subobserver_longitude(ra, dec, a0, d0, W)) % TWO_PI  # Fink -> 3D convention

    y = -np.cos(d0) * np.sin(ra - a0)
    x = np.sin(d0) * np.cos(dec) - np.cos(d0) * np.sin(dec) * np.cos(ra - a0)
    return aspect, np.arctan2(y, x), phi


def orientation_to_quaternion(aspect, pole_pa, phi):
    """Convert an orientation into a Three.js quaternion (camera frame: +X right, +Y up, +Z to observer).

    Parameters
    ----------
    aspect, pole_pa, phi : float
        Aspect angle, pole position angle and sub-observer longitude (rad).

    Returns
    -------
    list of float
        Quaternion [x, y, z, w] of the asteroid frame -> camera frame rotation.
    """
    z = unit([np.sin(aspect) * np.sin(pole_pa), np.sin(aspect) * np.cos(pole_pa), np.cos(aspect)])  # z_ast in the camera frame
    e0 = unit(np.array([0.0, 0.0, 1.0]) - z[2] * z)
    e1 = unit(np.cross(z, e0))
    x = np.cos(phi) * e0 - np.sin(phi) * e1  # x_ast in the camera frame
    y = np.cross(z, x)  # y_ast in the camera frame
    return Rotation.from_matrix(np.column_stack([x, y, z])).as_quat().tolist()


def radec_to_vector(ra, dec):
    """Unit vector of the direction (ra, dec) given in degrees."""
    ra, dec = np.radians([ra, dec])
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def sun_to_camera_vector(ra, dec, ra_sun, dec_sun):
    """Express the Sun direction (seen from the asteroid) in the camera frame.

    Parameters
    ----------
    ra, dec : float
        Asteroid position (degrees).
    ra_sun, dec_sun : float
        Sun position seen from the asteroid (degrees).

    Returns
    -------
    ndarray, shape (3,)
        Unit vector in the camera frame.
    """
    z = radec_to_vector(ra, dec)  # Z along the line of sight
    x = unit(np.cross([0.0, 0.0, 1.0], z))  # X in the plane of the sky
    y = unit(np.cross(z, x))  # Y in the plane of the sky
    return unit(np.array([x, y, z]) @ radec_to_vector(ra_sun, dec_sun))


def build_3d_orientation(ssoid, socca, jd):
    """Compute the SOCCA quaternion and the Sun direction for a given date.

    Parameters
    ----------
    ssoid : str
        Solar system object identifier.
    socca : dict
        SOCCA parameters (alpha0, delta0, phi0, period).
    jd : float
        Date (JD).

    Returns
    -------
    quaternion : list of float
        Asteroid -> camera quaternion [x, y, z, w].
    sun_direction : list of float
        Sun direction in the camera frame.
    """
    ra, dec, ra_sun, dec_sun, d_obs = get_ephemeris_position(ssoid, jd)
    aspect, pole_pa, phi = compute_orientation(
        socca["alpha0"], socca["delta0"], socca["phi0"],
        TWO_PI / socca["period"], SOCCA_T0, ra, dec, jd, d_obs,
    )
    return (orientation_to_quaternion(aspect, pole_pa, phi),
            sun_to_camera_vector(ra, dec, ra_sun, dec_sun).tolist())


def _rot_z(a):
    """Rotation matrix around Z by angle `a` (rad)."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rot_y(a):
    """Rotation matrix around Y by angle `a` (rad)."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def lci_rotation_matrix(lci, jd, d_obs):
    """Rotation from the native LCI frame to the ecliptic frame.

    Parameters
    ----------
    lci : dict
        LCI results (lamda, beta in degrees, period in days, phi0 in rad, t0 in JD).
    jd : float
        Observation date (JD).
    d_obs : float
        Earth-asteroid distance (au).

    Returns
    -------
    ndarray, shape (3, 3)
    """
    jd_lt = jd - d_obs / LIGHT_TIME_DAY_PER_AU
    lam, beta = np.radians(lci["lamda"]), np.radians(lci["beta"])
    W = (lci["phi0"] + TWO_PI / lci["period"] * (jd_lt - lci["t0"])) % TWO_PI
    return _rot_z(lam) @ _rot_y(np.pi / 2 - beta) @ _rot_z(W)


def lci_orientation_to_quaternion(lci, ra, dec, jd, d_obs):
    """Convert the LCI orientation into a Three.js quaternion (same camera frame as SOCCA).

    Parameters
    ----------
    lci : dict
        LCI results.
    ra, dec : float
        Asteroid position (degrees).
    jd : float
        Observation date (JD).
    d_obs : float
        Earth-asteroid distance (au).

    Returns
    -------
    list of float
        Quaternion [x, y, z, w].
    """
    r_ast_ecl = lci_rotation_matrix(lci, jd, d_obs)
    r_ecl_eq = Rotation.from_rotvec([OBLIQUITY, 0, 0]).as_matrix()

    z = -radec_to_vector(ra, dec)
    x = unit(np.cross([0.0, 0.0, 1.0], z))
    y = unit(np.cross(z, x))
    r_eq_cam = np.array([x, y, z])

    return Rotation.from_matrix(r_eq_cam @ r_ecl_eq @ r_ast_ecl).as_quat().tolist()


@app.callback(
    Output("lci-params", "data"),
    Output("model3d-lci-status", "children"),
    Input("model3d-shape-tabs", "value"),
    Input("socca-params", "data"),
    State("object-sso", "data"),
    prevent_initial_call=True, background=True,
    running=[(Output("model3d-shape-tabs", "disabled"), True, False)],
)
def compute_lci(tab, socca, object_sso):
    """Run the lightcurve inversion (or read it from the cache) when the LCI tab is selected.

    Parameters
    ----------
    tab : str
        Selected shape tab ("socca" or "lci").
    socca : dict
        SOCCA parameters, used as the starting point of the inversion.
    object_sso : str
        JSON of the Fink observations.

    Returns
    -------
    dict or None
        LCI results, None on failure.
    str
        Status message, empty on success.
    """
    if tab != "lci" or not socca or not object_sso:
        raise PreventUpdate

    pdf = pd.read_json(io.StringIO(object_sso))
    ssoid = str(pdf["i:ssnamenr"].iloc[0])

    out = get_lci_cache(ssoid)
    if out is None:
        try:
            obsex, jd0 = prepare_lci_obs(pdf, socca)
            out = run_lci(ssoid, obsex, socca, jd0)
        except (subprocess.SubprocessError, OSError, ValueError, KeyError) as e:
            _LOG.warning("LCI inversion failed for %s: %s", ssoid, e)
            return None, f"LCI inversion failed: {e}"
        save_lci_cache(ssoid, out)
        _LOG.info("LCI %s: rms=%.3f mag, period=%.6f d, %d vertices, %d faces, %.0f s",
                  ssoid, out["rms"], out["period"], len(out["vertices"]), len(out["faces"]), out["invtime"])

    return {**out, "ssoid": ssoid}, ""


@app.callback(
    Output("model3d-lci-results", "children"),
    Output("model3d-lci-results", "style"),
    Input("lci-params", "data"),
    Input("model3d-shape-tabs", "value"),
    Input("object-sso", "data"),
)
def display_lci_results(lci, shape, object_sso):
    """Show the LCI diagnostics (RMS, dark facet, mesh size) under the 3D view.

    Parameters
    ----------
    lci : dict
        LCI results.
    shape : str
        Selected shape tab.
    object_sso : str
        JSON of the Fink observations.

    Returns
    -------
    children, style
        Content and style of the diagnostics block (hidden if LCI is not shown).
    """
    hidden = [], {"display": "none"}
    if shape != "lci" or not lci or not object_sso:
        return hidden
    ssoid = str(pd.read_json(io.StringIO(object_sso))["i:ssnamenr"].iloc[0])
    if lci.get("ssoid") != ssoid:
        return hidden

    def metric(label, value, tooltip):
        """Build one diagnostic tile (label, value and hover tooltip)."""
        return html.Div(
            [html.Span(label, className="model3d-lci-label"),
             html.Span(value, className="model3d-lci-value")],
            className="model3d-lci-metric", title=tooltip,
        )

    rms, dark = lci.get("rms"), lci.get("dark_area")
    metrics = [
        metric("RMS", f"{rms:.3f} mag" if rms is not None else "N/A",
               "Root mean square of the photometric residuals."),
        metric("Dark facet area", f"{dark:.2f} %" if dark is not None else "N/A",
               "Relative area of the artificial dark facet."),
        metric("Vertices", str(len(lci["vertices"])),
               "Number of vertices in the reconstructed mesh."),
        metric("Faces", str(len(lci["faces"])),
               "Number of triangular faces in the reconstructed mesh."),
    ]
    return [
        html.Div("Lightcurve inversion diagnostics", className="model3d-lci-title"),
        html.Div(metrics, className="model3d-lci-metrics"),
    ], {"display": "block"}


@app.callback(
    Output("model-3d-params", "data"),
    Output("model-3d-jd", "data"),
    Input("socca-params", "data"),
    Input("sso-lightcurve", "clickData"),
    Input("sso-phasecurve-residual", "clickData"),
    Input("lci-params", "data"),
    State("object-sso", "data"),
    State("model3d-shape-tabs", "value"),
    prevent_initial_call=True,
)
def update_3d(socca, lc_click, pc_click, lci, object_sso, shape):
    """Update the parameters sent to the Three.js view.

    The date is the latest observation by default, or the one clicked on the
    lightcurve or on the phase curve residuals.

    Parameters
    ----------
    socca : dict
        SOCCA parameters.
    lc_click, pc_click : dict or None
        Click data of the lightcurve and of the phase curve residuals.
    lci : dict or None
        LCI results.
    object_sso : str
        JSON of the Fink observations.
    shape : str
        Selected shape tab.

    Returns
    -------
    dict
        Parameters for the 3D rendering.
    float
        Selected date (JD).
    """
    if not socca or not object_sso:
        raise PreventUpdate

    pdf = pd.read_json(io.StringIO(object_sso))
    ssoid = str(pdf["i:ssnamenr"].iloc[0])
    click = {"sso-lightcurve": lc_click, "sso-phasecurve-residual": pc_click}.get(ctx.triggered_id)

    jd = float(pdf["i:jd"].max())
    if click and click.get("points"):
        mjd = click["points"][0].get("customdata")  # None if the trace carries no date
        if mjd is not None:
            jd = float(mjd) + 2400000.5

    quaternion, sun_direction = build_3d_orientation(ssoid, socca, jd)
    params = {
        "ssoid": ssoid, "quaternion": quaternion, "sun_direction": sun_direction,
        "a_b": socca["a_b"], "a_c": socca["a_c"], "period": socca["period"],
        "shape": shape,
    }

    if lci and lci.get("ssoid") == ssoid:
        ra, dec, _, _, d_obs = get_ephemeris_position(ssoid, jd)
        params["lci"] = {
            "vertices": lci["vertices"],
            "faces": lci["faces"],
            "quaternion": lci_orientation_to_quaternion(lci, ra, dec, jd, d_obs),
        }

    return params, jd


@app.callback(
    Output("model-3d-date", "children"),
    Input("model-3d-jd", "data"),
    Input("model-3d-date-format", "value"),
)
def display_3d_date(jd, date_format):
    """Format the selected date as ISO (UTC), JD or MJD."""
    if jd is None:
        return ""
    if date_format == "jd":
        return f"{jd:.7f}"
    if date_format == "mjd":
        return f"{jd - 2400000.5:.7f}"
    return Time(jd, format="jd", scale="utc").isot.replace("T", " ") + " UTC"


# Redraw the Three.js scene when the parameters change
app.clientside_callback(
    """
    function(p) {
        if (!p) return "";
        window.dash_clientside.model3d.draw(p);
        return "";
    }
    """,
    Output("model-3d", "title"),
    Input("model-3d-params", "data"),
)

# Switch between the SOCCA ellipsoid and the LCI mesh without redrawing
app.clientside_callback(
    """
    function(v) {
        window.model3dShape = v;
        if (window.model3dSetShape) window.model3dSetShape(v);
        return window.dash_clientside.no_update;
    }
    """,
    Output("model3d-lci-dummy", "children"),
    Input("model3d-shape-tabs", "value"),
)