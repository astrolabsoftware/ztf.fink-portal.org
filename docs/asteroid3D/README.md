# 3D Asteroid Modeling

![3D asteroid visualization](figures/hektor.png)

The 3D asteroid modeling module allows users to visualize
the shape, orientation and solar illumination of asteroids
observed by ZTF, as seen from Earth at a given date.

The module is integrated into the Fink Science Portal.
Scientific computations are performed server-side in Python,
while interactive 3D rendering relies on
[Three.js](https://threejs.org/).

## Shape models

Two shape representations are available:

- A triaxial ellipsoid derived from the SOCCA model
  (Shape, Orientation and Colors Combined approach for Asteroids).
- A convex shape reconstructed using lightcurve inversion (LCI),
  initialized with SOCCA rotation parameters.

The observation geometry is obtained using the
[Miriade](https://ssp.imcce.fr/webservices/miriade/)
ephemeris service. The asteroid orientation is computed
by combining the rotation parameters with the observation
geometry, taking into account the light travel time.

## Code structure

The implementation is distributed across several files:

- `apps/asteroid3d.py`: 3D interface, ephemeris retrieval,
  orientation, solar illumination and Dash callbacks.
- `apps/lci3d.py`: photometric data preparation,
  convex lightcurve inversion and shape reconstruction.
- `apps/plotting.py`: photometric fitting, SOCCA parameter
  caching and interaction with the lightcurve and residual plots.
- `apps/summary.py`: integration into the Solar System
  object page.
- `apps/sso/cards.py`: integration of the 3D Model section.
- `assets/model3d.js`: geometry construction, 3D rendering,
  lighting and user interactions.
- `assets/model3d.css`: interface styling.

## Visualization

The visualization is accessible from the Solar System
object page through the 3D Model section.

By default, the asteroid is displayed at the date of the
most recent available observation. The observation date
can be changed by clicking on a photometric point in the
lightcurve or residual plot.

The interface provides several interactive features:

- Manual rotation and zoom.
- Automatic asteroid rotation.
- Fullscreen visualization.
- Longitude and latitude grid.
- Asteroid reference frame (x, y, z axes).
- Reset to the computed observation orientation.
- OBJ model export.
  
## Technical documentation

For further details on the mathematical formulation, asteroid orientation,
convex lightcurve inversion (LCI), and implementation in the Fink portal,
please refer to the following document:

[Technical documentation: 3D visualization of asteroids (PDF)](./Technical_documentation__3D_visualization_of_asteroids.pdf)
