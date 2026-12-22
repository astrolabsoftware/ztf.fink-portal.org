// Copyright 2026 AstroLab Software
// Author: Gwenaëlle Ducastel
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/**
 * Build a longitude and latitude grid texture, with one line every 10 degrees.
 * @returns {THREE.CanvasTexture} Texture to map onto the ellipsoid.
 */
function makeGridTexture() {
    const canvas = document.createElement("canvas");
    canvas.width = 1440;
    canvas.height = 720;
    const ctx = canvas.getContext("2d");

    // Gray background with green grid lines
    ctx.fillStyle = "#777777";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#00ff00";
    ctx.lineWidth = 2;

    ctx.beginPath();

    // Meridians
    for (let lon = 0; lon <= 360; lon += 10) {
        ctx.moveTo((lon / 360) * canvas.width, 0);
        ctx.lineTo((lon / 360) * canvas.width, canvas.height);
    }

    // Parallels
    for (let lat = -90; lat <= 90; lat += 10) {
        ctx.moveTo(0, ((lat + 90) / 180) * canvas.height);
        ctx.lineTo(canvas.width, ((lat + 90) / 180) * canvas.height);
    }

    ctx.stroke();

    return new THREE.CanvasTexture(canvas);
}

/**
 * Convert a Three.js geometry into OBJ text.
 * @param {THREE.BufferGeometry} geometry Geometry with position, and optionally normal, uv and index.
 * @returns {string} Content of the OBJ file.
 */
function geometryToOBJ(geometry) {
    const positions = geometry.getAttribute("position");
    const normals = geometry.getAttribute("normal");
    const uvs = geometry.getAttribute("uv");
    const indices = geometry.getIndex();
    const lines = ["# SOCCA ellipsoid"];

    // Vertices
    for (let i = 0; i < positions.count; i++) {
        lines.push(`v ${positions.getX(i)} ${positions.getY(i)} ${positions.getZ(i)}`);
    }
    // Texture coordinates
    if (uvs) {
        for (let i = 0; i < uvs.count; i++) {
            lines.push(`vt ${uvs.getX(i)} ${uvs.getY(i)}`);
        }
    }
    // Normals
    if (normals) {
        for (let i = 0; i < normals.count; i++) {
            lines.push(`vn ${normals.getX(i)} ${normals.getY(i)} ${normals.getZ(i)}`);
        }
    }

    // OBJ indices start at 1
    const vertexIndex = i => (indices ? indices.getX(i) : i) + 1;
    const count = indices ? indices.count : positions.count;
    // Triangular faces
    for (let i = 0; i < count; i += 3) {
        const a = vertexIndex(i), b = vertexIndex(i + 1), c = vertexIndex(i + 2);
        lines.push(`f ${a}/${a}/${a} ${b}/${b}/${b} ${c}/${c}/${c}`);
    }

    return lines.join("\n") + "\n";
}

/**
 * Convert the LCI mesh into OBJ text, keeping the original vertices and faces.
 * @param {{vertices: number[][], faces: number[][]}} lci LCI mesh with 0-based face indices.
 * @returns {string} Content of the OBJ file.
 */
function lciToOBJ(lci) {
    const lines = ["# SOCCA LCI convexinv model"];
    for (const [x, y, z] of lci.vertices) lines.push(`v ${x} ${y} ${z}`);
    // OBJ indices start at 1
    for (const [a, b, c] of lci.faces) lines.push(`f ${a + 1} ${b + 1} ${c + 1}`);
    return lines.join("\n") + "\n";
}

/**
 * Add an ambient light and a directional Sun light to the scene.
 * @param {THREE.Scene} scene Scene to light.
 * @param {THREE.Vector3} sunPosition Position of the Sun light.
 */
function addLights(scene, sunPosition) {
    const ambientLight = new THREE.AmbientLight(0xffffff);
    const sunLight = new THREE.DirectionalLight(0xffffff);
    ambientLight.intensity = 0.01;
    sunLight.intensity = 1.85;
    sunLight.position.copy(sunPosition);
    scene.add(ambientLight, sunLight);
}

/**
 * Build the X, Y and Z axes as thin arrows with small letters, drawn on top of the asteroid.
 * @param {number} size Length of each arrow.
 * @returns {THREE.Group} Group holding the arrows and their labels.
 */
function makeAxes(size) {
    const group = new THREE.Group();

    // One arrow and one letter per axis: [letter, color, x, y, z]
    for (const [letter, color, x, y, z] of [["X", "#ff5555", 1, 0, 0], ["Y", "#55dd55", 0, 1, 0], ["Z", "#5599ff", 0, 0, 1]]) {
        const dir = new THREE.Vector3(x, y, z);

        // Arrow from the center outwards (length, head length, head width)
        group.add(new THREE.ArrowHelper(dir, new THREE.Vector3(), size, color, size * 0.12, size * 0.05));

        // Letter drawn on a small 2D canvas
        const canvas = document.createElement("canvas");
        canvas.width = canvas.height = 64;
        const ctx = canvas.getContext("2d");
        ctx.font = "32px sans-serif";
        ctx.fillStyle = color;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(letter, 32, 32);

        // The sprite always faces the camera and sits just after the arrow head
        const label = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(canvas) }));
        label.position.copy(dir).multiplyScalar(size * 1.15);
        label.scale.setScalar(size * 0.2);
        group.add(label);
    }

    // Draw on top of the asteroid, slightly transparent to stay discreet.
    // traverse applies the settings to each arrow line and cone, and to the labels.
    group.traverse(o => {
        o.renderOrder = 10;               // drawn after the asteroid
        if (o.material) {
            o.material.depthTest = false; // visible even through the asteroid
            o.material.transparent = true;
            o.material.opacity = 0.85;
        }
    });

    return group;
}

window.dash_clientside = Object.assign({}, window.dash_clientside, {
    model3d: {
        /**
         * Build or rebuild the Three.js scene from the parameters computed by Dash.
         * @param {Object} p Parameters: quaternion, sun_direction, a_b, a_c, period, shape, ssoid and optionally lci.
         * @returns {string} Empty string, required by the Dash clientside callback.
         */
        draw: function (p) {
            if (!p || !p.a_b || !p.a_c) return "";

            const container = document.getElementById("model-3d");
            if (!container) return "";

            // Free the previous rendering
            if (window.model3dCleanup) window.model3dCleanup();
            container.innerHTML = "";
            // Initial state of the buttons, since draw can be re-run by the reset button
            document.querySelectorAll(".model3d-view button").forEach(b => b.classList.remove("active"));
            document.getElementById("model3d-play-button").title = "Play / Pause asteroid rotation";
            document.getElementById("model3d-rotate-button").title = "Enable manual rotation";

            const resetButton = document.getElementById("model3d-reset-button");
            resetButton.disabled = true;   // disabled until something changes

            // Scene, camera and renderer
            const w = container.clientWidth, h = container.clientHeight;
            const scene = new THREE.Scene();
            scene.background = new THREE.Color(0x000000);

            const camera = new THREE.PerspectiveCamera(25, w / h, 0.1, 1000);
            let zoom = 4;
            const renderer = new THREE.WebGLRenderer({ antialias: true });
            renderer.setSize(w, h);
            container.appendChild(renderer.domElement);

            // On-demand rendering
            let rafId = null;              // pending animation frame
            let lastTime = null;           // timestamp of the previous frame
            let playing = false;           // automatic rotation enabled or not
            let visible = true;            // false when the container is hidden
            const rotationDuration = 10;   // seconds per full turn

            /** Request a new frame, unless one is already pending. */
            function requestRender() {
                if (!rafId) rafId = requestAnimationFrame(frame);
            }

            /**
             * Render one frame and schedule the next one only if the rotation is playing.
             * @param {number} time Timestamp given by requestAnimationFrame (ms).
             */
            function frame(time) {
                rafId = null;   // frame consumed

                if (!visible) {      // container hidden: stop the loop
                    lastTime = null;
                    return;
                }

                if (playing) {
                    if (lastTime !== null) {
                        const dt = Math.min(time - lastTime, 100);
                        const dAngle = 2 * Math.PI * dt / (rotationDuration * 1000);
                        asteroidGroup.rotateZ(dAngle);
                        if (lciGroup) lciGroup.rotateZ(dAngle);
                    }
                    lastTime = time;
                } else {
                    lastTime = null;
                }

                controls.update();
                renderer.render(scene, camera);

                if (playing) requestRender();  // keep looping only when needed
            }

            // Pause rendering when the container is not visible (Dash tab change)
            const visibilityObserver = new IntersectionObserver(function (entries) {
                visible = entries[0].isIntersecting;
                if (visible) requestRender();   // redraw when the container is back
            });
            visibilityObserver.observe(container);

            // Fullscreen and renderer resize
            const view = document.querySelector(".model3d-view");
            document.getElementById("model3d-fullscreen").onclick = function () {
                if (!document.fullscreenElement) view.requestFullscreen();
                else document.exitFullscreen();
            };

            /** Resize the renderer and the camera when entering or leaving fullscreen. */
            const onFullscreen = function () {
                renderer.setSize(container.clientWidth, container.clientHeight);
                camera.aspect = container.clientWidth / container.clientHeight;
                camera.updateProjectionMatrix();
                requestRender();
            };
            document.addEventListener("fullscreenchange", onFullscreen);

            // SOCCA ellipsoid.
            // SphereGeometry uses Y as polar axis, while SOCCA uses Z as rotation axis.
            let geometry = new THREE.SphereGeometry(1, 64, 32);
            geometry.rotateX(Math.PI / 2);
            geometry.scale(1, 1 / p.a_b, 1 / p.a_c);  // SOCCA axis ratios

            const grayMaterial = new THREE.MeshLambertMaterial({ color: 0x777777, side: THREE.DoubleSide });
            const object = new THREE.Mesh(geometry, grayMaterial);

            // Keep the OBJ in memory for the view and download links
            const objUrl = URL.createObjectURL(new Blob([geometryToOBJ(geometry)], { type: "text/plain" }));

            const viewLink = document.getElementById("model3d-view-obj");
            viewLink.href = objUrl;
            viewLink.target = "_blank";

            const downloadLink = document.getElementById("model3d-download-obj");
            downloadLink.href = objUrl;
            downloadLink.download = "asteroid_socca.obj";

            // Center the object
            const box = new THREE.Box3().setFromObject(object);
            const center = box.getCenter(new THREE.Vector3());
            const objectSize = box.getSize(new THREE.Vector3());
            const maxSize = Math.max(objectSize.x, objectSize.y, objectSize.z);
            object.position.sub(center);

            const asteroidGroup = new THREE.Group();
            asteroidGroup.add(object);

            // Axes of the asteroid frame
            const axes = makeAxes(maxSize * 0.6);
            asteroidGroup.add(axes);

            // SOCCA orientation, the quaternion order is [x, y, z, w]
            const q0 = p.quaternion;
            if (q0 && q0.length === 4) asteroidGroup.quaternion.set(q0[0], q0[1], q0[2], q0[3]).normalize();
            scene.add(asteroidGroup);

            // Sun direction
            const sunDirection = new THREE.Vector3(0, 0, 1);
            if (p.sun_direction) {
                sunDirection.set(p.sun_direction[0], p.sun_direction[1], p.sun_direction[2]);
            }
            sunDirection.normalize();
            const sunPosition = sunDirection.clone().multiplyScalar(maxSize * 10);
            addLights(scene, sunPosition);

            // Globe button: show or hide the latitude and longitude grid
            const gridMaterial = new THREE.MeshLambertMaterial({ map: makeGridTexture(), side: THREE.DoubleSide });
            let gridVisible = false;
            const gridButton = document.getElementById("model3d-coordinates-button");

            gridButton.onclick = function () {
                gridVisible = !gridVisible;
                object.material = gridVisible ? gridMaterial : grayMaterial;
                gridButton.classList.toggle("active", gridVisible);
                requestRender();
            };

            // LCI shape: convexinv mesh in its own group
            let lciGroup = null, lciGeometry = null, lciMaterial = null, lciAxes = null, lciObjUrl = null;

            if (p.lci && p.lci.vertices && p.lci.faces) {
                // OBJ of the real mesh, built from the original vertices before any transformation
                lciObjUrl = URL.createObjectURL(new Blob([lciToOBJ(p.lci)], { type: "text/plain" }));

                lciGeometry = new THREE.BufferGeometry();
                lciGeometry.setAttribute("position",
                    new THREE.Float32BufferAttribute(p.lci.vertices.flat(), 3));
                lciGeometry.setIndex(p.lci.faces.flat());
                lciGeometry.computeVertexNormals();     // smooth normals, since vertices are shared

                // Uniform scaling without recentering: the origin of the .model file lies on
                // the rotation axis, and moving it would break the rotation around z_ast
                lciGeometry.computeBoundingBox();
                const sz = lciGeometry.boundingBox.getSize(new THREE.Vector3());
                const s = maxSize / Math.max(sz.x, sz.y, sz.z);
                lciGeometry.scale(s, s, s);

                lciMaterial = new THREE.MeshLambertMaterial({ color: 0x777777, side: THREE.DoubleSide });
                lciGroup = new THREE.Group();
                lciGroup.add(new THREE.Mesh(lciGeometry, lciMaterial));
                lciAxes = makeAxes(maxSize * 0.6);
                lciAxes.visible = axes.visible;
                lciGroup.add(lciAxes);
                const q = p.lci.quaternion;
                if (q && q.length === 4) lciGroup.quaternion.set(q[0], q[1], q[2], q[3]).normalize();
                scene.add(lciGroup);
            }

            let shape = "socca";

            /**
             * Switch between the SOCCA ellipsoid and the LCI mesh without redrawing.
             * Falls back to SOCCA if the LCI mesh is not available.
             * @param {string} s Requested shape ("socca" or "lci").
             */
            function setShape(s) {
                shape = (s === "lci" && lciGroup) ? "lci" : "socca";
                asteroidGroup.visible = shape === "socca";
                if (lciGroup) lciGroup.visible = shape === "lci";
                // CSS hides the grid button (the LCI mesh has no uv) and moves the other buttons up
                view.classList.toggle("is-lci", shape === "lci");

                // View and download links point to the OBJ of the displayed shape
                const url = shape === "lci" ? lciObjUrl : objUrl;
                viewLink.href = url;
                downloadLink.href = url;
                downloadLink.download = shape === "lci" ? "asteroid_lci.obj" : "asteroid_socca.obj";

                requestRender();
            }
            window.model3dSetShape = setShape;
            setShape(window.model3dShape || p.shape);

            // Camera
            camera.position.set(0, 0, maxSize * zoom);
            camera.up.set(0, 1, 0);
            camera.near = maxSize * 0.01;
            camera.far = maxSize * 100;
            camera.updateProjectionMatrix();
            camera.lookAt(0, 0, 0);

            /**
             * Zoom in or out by changing the camera distance, keeping the view angle.
             * @param {number} factor Factor applied to the distance (below 1 zooms in).
             */
            function setZoom(factor) {
                zoom = Math.min(10, Math.max(1.5, zoom * factor));
                camera.position.setLength(maxSize * zoom);
                requestRender();
            }
            document.getElementById("model3d-zoom-in").onclick = function () { setZoom(0.8); };
            document.getElementById("model3d-zoom-out").onclick = function () { setZoom(1.25); };

            // Free manual rotation around the three axes
            const controls = new THREE.TrackballControls(camera, renderer.domElement);

            controls.rotateSpeed = 2.0;
            controls.staticMoving = true;
            controls.noRotate = true;
            controls.noZoom = true;
            controls.noPan = true;

            controls.addEventListener("change", requestRender);
            controls.addEventListener("start", requestRender);

            renderer.domElement.addEventListener("pointermove", () => {
                if (!controls.noRotate) requestRender();
            });

            // Reset button: simply redraw the scene
            resetButton.onclick = function () { window.dash_clientside.model3d.draw(p); };

            // Save the scene (asteroid and axes) as a PNG image
            const saveButton = document.getElementById("model3d-save-button");
            saveButton.onclick = function () {
                renderer.render(scene, camera);   // render right before the capture, so preserveDrawingBuffer is not needed
                const link = document.createElement("a");
                link.href = renderer.domElement.toDataURL("image/png");
                link.download = `asteroid_${p.ssoid}_${shape}.png`;
                link.click();
            };

            // The reset button is enabled as soon as a button is clicked or the view is moved
            view.onclick = function (e) {
                const b = e.target.closest("button");
                if (b && b !== resetButton && b !== saveButton) resetButton.disabled = false;
            };
            controls.addEventListener("change", function () { resetButton.disabled = false; });

            // Manual rotation toggle
            const rotateButton = document.getElementById("model3d-rotate-button");

            rotateButton.onclick = function () {
                controls.noRotate = !controls.noRotate;

                rotateButton.title = controls.noRotate
                    ? "Enable manual rotation"
                    : "Disable manual rotation";

                rotateButton.classList.toggle("active", !controls.noRotate);
            };

            // Automatic rotation, one full turn in 10 seconds
            const playButton = document.getElementById("model3d-play-button");
            playButton.onclick = function () {
                playing = !playing;
                playButton.title = playing ? "Pause asteroid rotation" : "Play asteroid rotation";
                playButton.classList.toggle("active", playing);
                requestRender();   // restart the loop, which stops while paused
            };

            // Show or hide the axes
            const axesButton = document.getElementById("model3d-axes-button");
            axesButton.classList.add("active");   // axes are visible by default
            axesButton.onclick = function () {
                axes.visible = !axes.visible;
                if (lciAxes) lciAxes.visible = axes.visible;
                axesButton.classList.toggle("active", axes.visible);
                requestRender();
            };

            /** Free all the resources of the current rendering, called before the next draw. */
            window.model3dCleanup = function () {
                if (rafId) cancelAnimationFrame(rafId);   // cancel the pending frame
                visibilityObserver.disconnect();          // stop watching the container
                document.removeEventListener("fullscreenchange", onFullscreen);
                controls.dispose();                       // remove the camera controls
                geometry.dispose();                       // free the ellipsoid geometry
                grayMaterial.dispose();                   // free the gray material
                gridMaterial.map.dispose();               // free the grid texture
                gridMaterial.dispose();                   // free the grid material
                renderer.dispose();                       // free the renderer resources
                renderer.forceContextLoss();              // free the WebGL context
                URL.revokeObjectURL(objUrl);              // revoke the temporary OBJ URL
                if (lciGeometry) lciGeometry.dispose();
                if (lciMaterial) lciMaterial.dispose();
                if (lciObjUrl) URL.revokeObjectURL(lciObjUrl);
                delete window.model3dSetShape;
            };

            requestRender();   // first frame

            return "";
        }
    }
});