// Run the page's browser side: the camera's stream, the theme, the sidebar, the lasso, and the status popups.
window.sketchloop = {
    // Apply Gradio's dark class to the whole document and keep native controls in the same color scheme.
    applyTheme(theme) {
        this.activeTheme = theme;
        document.documentElement.classList.toggle("dark", theme === "dark");
        document.body.classList.toggle("dark", theme === "dark");
        document.documentElement.style.colorScheme = theme;
        this.syncThemeControls();
    },

    // HTML header controls can mount after the head script, so the existing page watcher also synchronizes them.
    syncThemeControls() {
        document.querySelectorAll("[data-sketchloop-theme]").forEach(button => {
            button.setAttribute("aria-pressed", String(button.dataset.sketchloopTheme === this.activeTheme));
        });
    },

    // Prefer a saved browser choice, otherwise follow the operating system. Storage failures do not block switching.
    initializeTheme() {
        const system = window.matchMedia("(prefers-color-scheme: dark)");
        try {
            const saved = localStorage.getItem("sketchloop.theme");
            this.themePreference = ["light", "dark"].includes(saved) ? saved : null;
        } catch {
            this.themePreference = null;
        }
        const refresh = () => this.applyTheme(this.themePreference ?? (system.matches ? "dark" : "light"));
        refresh();
        system.addEventListener("change", refresh);

        // Delegate clicks so keyboard activation works and controls need no server request or model reload.
        document.addEventListener("click", event => {
            const button = event.target.closest?.("[data-sketchloop-theme]");
            if (!button) return;
            this.themePreference = button.dataset.sketchloopTheme;
            try {
                localStorage.setItem("sketchloop.theme", this.themePreference);
            } catch {
                // Keep the choice for this page when browser storage is unavailable.
            }
            refresh();
        });

        // Apply a preference selected in another tab without changing any experiment state.
        window.addEventListener("storage", event => {
            if (event.key !== "sketchloop.theme") return;
            this.themePreference = ["light", "dark"].includes(event.newValue) ? event.newValue : null;
            refresh();
        });
    },

    // Fold the sidebar to its rail or open it, keeping the choice in this browser only. Folding only narrows the sidebar, so
    // the camera inside it keeps streaming.
    initializeSidebar() {
        try {
            this.sidebarFolded = localStorage.getItem("sketchloop.sidebar") === "folded";
        } catch {
            this.sidebarFolded = false;
        }
        const apply = () => {
            document.documentElement.classList.toggle("sidebar-folded", this.sidebarFolded);
            this.syncSidebarControls();
        };
        apply();

        // The fold button toggles the sidebar, and the logo opens it from the rail.
        document.addEventListener("click", event => {
            const control = event.target.closest?.("[data-sketchloop-sidebar]");
            if (!control || (control.dataset.sketchloopSidebar === "open" && !this.sidebarFolded)) return;
            this.sidebarFolded = !this.sidebarFolded;
            try {
                localStorage.setItem("sketchloop.sidebar", this.sidebarFolded ? "folded" : "open");
            } catch {
                // Keep the choice for this page when browser storage is unavailable.
            }
            apply();
        });
    },

    // Name what the fold button does next. The sidebar can mount after this script, so the page watcher calls this too.
    syncSidebarControls() {
        const label = this.sidebarFolded ? "Open sidebar" : "Close sidebar";
        document.querySelectorAll(".fold-button").forEach(button => {
            if (button.title === label) return;
            button.title = label;
            button.setAttribute("aria-label", label);
            button.setAttribute("aria-expanded", String(!this.sidebarFolded));
        });
    },

    // Make the settings menu a popup the sidebar's button opens below itself, listing the files anew each time.
    syncSettingsMenu() {
        const menu = document.getElementById("settings-menu");
        if (!menu || menu.popover) return;
        menu.popover = "auto";
        menu.addEventListener("beforetoggle", event => {
            if (event.newState !== "open") return;
            const button = document.querySelector("#settings-button button").getBoundingClientRect();
            menu.style.top = `${button.bottom + 10}px`;
            menu.style.left = `${Math.max(8, Math.min(button.left, window.innerWidth - 316))}px`;
            document.getElementById("settings-refresh")?.click();
        });
    },

    // Press Gradio's hidden grant or record control once, then wait before pressing again, longer after a grant, so the
    // permission prompt is not asked for twice. Recheck the selectors after Gradio upgrades.
    startWebcam(webcam) {
        if (Date.now() < (this.webcamWaitUntil ?? 0)) return;

        const grant = webcam.querySelector('[title="grant webcam access"] button');
        const record = webcam.querySelector('[title="start recording"]')?.closest("button");
        (grant ?? record)?.click();
        this.webcamWaitUntil = Date.now() + (grant ? 1500 : 600);
    },

    // Name what each Camera choice does on hover.
    cameraModeTips: {
        Off: "Nothing streamed or saved",
        Stream: "Preprocess and show the sketch",
        Record: "Stream and save frames for research",
    },

    // Keep the browser's stream in step with the Camera control: streaming on Stream and Record, started again when the
    // browser drops it, and stopped on Off. Record also shows a badge with the time since the recording started.
    syncCameraMode() {
        const webcam = document.getElementById("webcam");
        const control = document.getElementById("camera-mode");
        if (!webcam?.offsetParent || !control) return;

        control.querySelectorAll("label").forEach(label => {
            const tip = this.cameraModeTips[label.querySelector("input")?.value];
            if (tip && label.title !== tip) label.title = tip;
        });
        const mode = control.querySelector("input:checked")?.value ?? "Off";
        const stop = webcam.querySelector('[title="stop recording"]')?.closest("button");
        if (mode !== "Off" && !stop) this.startWebcam(webcam);
        if (mode === "Off" && stop) stop.click();
        this.showRecordingBadge(webcam, control, mode);
    },

    // ui.py marks the control with the recording's start in Unix seconds, which a reload or another tab shares.
    showRecordingBadge(webcam, control, mode) {
        const mark = [...control.classList].find(name => name.startsWith("recording-since-"));
        const since = Number(mark?.slice("recording-since-".length));
        let badge = webcam.querySelector(".rec-badge");
        if (mode !== "Record" || !since) {
            badge?.remove();
            return;
        }

        if (!badge) {
            badge = document.createElement("div");
            badge.className = "rec-badge";
            webcam.style.position = "relative";
            webcam.appendChild(badge);
        }
        const seconds = Math.max(0, Math.floor(Date.now() / 1000 - since));
        const pad = value => String(value).padStart(2, "0");
        badge.textContent = `REC ${pad(Math.floor(seconds / 60))}:${pad(seconds % 60)}`;
    },

    // Keep a gesture layer over the sketch image in lasso mode (full drag/click) or guide-view mode (right-click dismiss only).
    syncLassoLayer() {
        const view = document.getElementById("study-sketch-view");
        const image = view?.querySelector("img");
        let layer = view?.querySelector("canvas.lasso-layer");
        const interactive = view?.classList.contains("lasso") || view?.classList.contains("guide-view");
        if (!interactive || !image) {
            layer?.remove();
            this.lasso = this.sent = null;
            return;
        }
        if (!layer) {
            layer = document.createElement("canvas");
            layer.className = "lasso-layer";
            layer.addEventListener("pointerdown", event => this.beginLasso(event, layer));
            layer.addEventListener("pointermove", event => this.extendLasso(event, layer));
            layer.addEventListener("pointerup", event => this.endLasso(event, layer));
            layer.addEventListener("pointercancel", () => { this.lasso = null; this.drawLasso(layer); });
            layer.addEventListener("contextmenu", event => this.dismissPiece(event, layer));
            view.style.position = "relative";
            view.appendChild(layer);
        }

        // Cover the image box exactly, resizing only between drags.
        const box = image.getBoundingClientRect();
        const frame = view.getBoundingClientRect();
        Object.assign(layer.style, {left: `${box.left - frame.left}px`, top: `${box.top - frame.top}px`,
                                    width: `${box.width}px`, height: `${box.height}px`});
        if (!this.lasso && (layer.width !== Math.round(box.width) || layer.height !== Math.round(box.height))) {
            layer.width = Math.round(box.width);
            layer.height = Math.round(box.height);
            this.drawLasso(layer);
        }

        // Keep a sent outline while ui.py marks the status as waiting, and clear it once the answer shows.
        this.settleSentLasso(layer);
    },

    // Clear the sent outline once the answer arrived, fading the circled area out so the new piece seems to appear from it.
    settleSentLasso(layer) {
        const waiting = document.querySelector("#participant-status.lasso-pending");
        const answered = this.gestureBox()?.value === "";
        if (!this.sent || waiting || !(answered || Date.now() - this.sent.at > 5000)) return;
        if (answered) this.addEffect({kind: "fade", path: this.sent.screen});
        this.sent = null;
        this.drawLasso(layer);
    },

    // Start a short effect over the sketch, such as a click's ripple or an answered lasso's fade, and keep frames coming.
    addEffect(effect) {
        if (this.reducedMotion()) return;
        (this.effects ??= []).push({...effect, at: performance.now()});
        this.animate();
    },

    reducedMotion() {
        return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    },

    // Redraw the lasso layer every frame while a lasso waits or an effect plays, then stop, so an idle page draws nothing.
    animate() {
        if (this.animating) return;
        this.animating = true;
        const step = () => {
            const layer = document.querySelector("#study-sketch-view canvas.lasso-layer");
            const now = performance.now();
            this.effects = (this.effects ?? []).filter(effect => now - effect.at < 450);
            if (layer) {
                this.settleSentLasso(layer);
                this.drawLasso(layer);
            }
            if (layer && (this.sent || this.effects.length)) requestAnimationFrame(step);
            else this.animating = false;
        };
        requestAnimationFrame(step);
    },

    // Map a pointer over the layer to sketch pixels, since the image keeps its shape inside its box. The sketch's size is
    // kept from the last loaded frame, because a frame still loading reads as zero and would turn the point into null.
    toSketchPixel(event, layer) {
        const image = document.querySelector("#study-sketch-view img");
        if (image?.naturalWidth) this.sketchSize = [image.naturalWidth, image.naturalHeight];
        if (!this.sketchSize) return null;
        const [width, height] = this.sketchSize;
        const box = layer.getBoundingClientRect();
        const scale = Math.min(box.width / width, box.height / height);
        const x = Math.round((event.clientX - box.left - (box.width - width * scale) / 2) / scale);
        const y = Math.round((event.clientY - box.top - (box.height - height * scale) / 2) / scale);
        return [Math.min(Math.max(x, 0), width - 1), Math.min(Math.max(y, 0), height - 1)];
    },

    // Trace a path of screen points on the layer, closing it when asked.
    tracePath(context, path, closed) {
        context.beginPath();
        context.moveTo(...path[0]);
        path.slice(1).forEach(point => context.lineTo(...point));
        if (closed) context.closePath();
    },

    // Draw the sent outline and the one being dragged, dashed in indigo so neither looks like pencil. A sent outline's dashes
    // march and its inside glows softly while the suggestion is prepared, and effects play over both.
    drawLasso(layer) {
        const context = layer.getContext("2d");
        const now = performance.now();
        const still = this.reducedMotion();
        context.clearRect(0, 0, layer.width, layer.height);
        Object.assign(context, {lineWidth: 3, lineCap: "round", lineJoin: "round"});
        if (this.sent?.screen?.length) {
            const pulse = still ? 0.5 : 0.5 + 0.5 * Math.sin(now / 260);
            this.tracePath(context, this.sent.screen, true);
            context.fillStyle = `rgba(79, 70, 229, ${0.06 + 0.06 * pulse})`;
            context.fill();
            context.setLineDash([10, 7]);
            context.lineDashOffset = still ? 0 : -now / 40;
            context.strokeStyle = "#4f46e5";
            context.stroke();
        }
        if (this.lasso?.screen?.length) {
            this.tracePath(context, this.lasso.screen, false);
            context.setLineDash([10, 7]);
            context.lineDashOffset = 0;
            context.strokeStyle = "#4f46e5";
            context.stroke();
        }
        this.drawEffects(context, now);
    },

    // Draw each playing effect at its share done: a ring growing from a click, or an answered lasso's glow fading out.
    drawEffects(context, now) {
        context.setLineDash([]);
        for (const effect of this.effects ?? []) {
            const share = Math.min((now - effect.at) / 450, 1);
            const fade = 1 - share;
            if (effect.kind === "ripple") {
                context.beginPath();
                context.arc(effect.x, effect.y, 6 + 22 * share, 0, 2 * Math.PI);
                context.strokeStyle = effect.color.replace("ALPHA", (0.8 * fade).toFixed(3));
                context.lineWidth = 3 * fade + 1;
                context.stroke();
            } else if (effect.kind === "fade" && effect.path?.length) {
                this.tracePath(context, effect.path, true);
                context.fillStyle = `rgba(79, 70, 229, ${(0.16 * fade).toFixed(3)})`;
                context.fill();
                context.strokeStyle = `rgba(79, 70, 229, ${fade.toFixed(3)})`;
                context.lineWidth = 3;
                context.stroke();
            }
        }
    },

    beginLasso(event, layer) {
        if (event.button !== 0 || this.lasso || !layer.parentElement?.classList.contains("lasso")) return;
        layer.setPointerCapture(event.pointerId);
        const point = this.toSketchPixel(event, layer);
        this.lasso = {screen: [[event.offsetX, event.offsetY]], points: point ? [point] : [], reach: 0};
        event.preventDefault();
    },

    // Extend the dragged path, or show a pointer over a colored piece so the person sees it can be clicked away.
    extendLasso(event, layer) {
        const lasso = this.lasso;
        if (!lasso) {
            const idleCursor = layer.parentElement?.classList.contains("lasso") ? "crosshair" : "default";
            layer.style.cursor = this.isOverPiece(event, layer) ? "pointer" : idleCursor;
            return;
        }
        const [startX, startY] = lasso.screen[0];
        const local = [event.offsetX, event.offsetY];
        lasso.reach = Math.max(lasso.reach, Math.hypot(local[0] - startX, local[1] - startY));
        lasso.screen.push(local);
        const point = this.toSketchPixel(event, layer);
        if (point) lasso.points.push(point);
        this.drawLasso(layer);
    },

    // Look for a strongly colored pixel near the pointer, since pencil and paper are gray and pieces are colored.
    isOverPiece(event, layer) {
        const image = document.querySelector("#study-sketch-view img");
        if (!image?.complete || !image.naturalWidth) return false;
        try {
            if (this.sampledSource !== image.currentSrc) {
                this.sampler ??= document.createElement("canvas");
                Object.assign(this.sampler, {width: image.naturalWidth, height: image.naturalHeight});
                this.sampler.getContext("2d", {willReadFrequently: true}).drawImage(image, 0, 0);
                this.sampledSource = image.currentSrc;
            }
            const [x, y] = this.toSketchPixel(event, layer);
            const reach = 6;
            const pixels = this.sampler.getContext("2d").getImageData(x - reach, y - reach, 2 * reach + 1, 2 * reach + 1).data;
            for (let index = 0; index < pixels.length; index += 4) {
                const channels = [pixels[index], pixels[index + 1], pixels[index + 2]];
                if (pixels[index + 3] && Math.max(...channels) - Math.min(...channels) > 60) return true;
            }
        } catch {
            // An image the browser will not read leaves the plain cursor.
        }
        return false;
    },

    // A right click hides the piece under it, instead of opening the browser's menu.
    dismissPiece(event, layer) {
        event.preventDefault();
        const point = this.toSketchPixel(event, layer);
        if (!point) return;
        const [x, y] = point;
        this.lasso = null;
        this.addEffect({kind: "ripple", x: event.offsetX, y: event.offsetY, color: "rgba(220, 38, 38, ALPHA)"});
        this.drawLasso(layer);
        this.sendGesture({kind: "dismiss", x, y});
    },

    // A short left press is a click that shows the next suggestion in a piece's lasso, and a longer drag is a lasso.
    endLasso(event, layer) {
        const lasso = this.lasso;
        if (!lasso) return;
        this.lasso = null;
        if (!lasso.points.length) {
            this.drawLasso(layer);
            return;
        }
        if (lasso.reach < 6) {
            const [x, y] = lasso.points[0];
            const [screenX, screenY] = lasso.screen[0];
            this.addEffect({kind: "ripple", x: screenX, y: screenY, color: "rgba(79, 70, 229, ALPHA)"});
            this.drawLasso(layer);
            this.sendGesture({kind: "click", x, y});
            return;
        }
        const step = Math.ceil(lasso.points.length / 1000);
        const points = lasso.points.filter((point, index) => index % step === 0);
        this.sent = {screen: lasso.screen, at: Date.now()};
        this.drawLasso(layer);
        this.animate();
        this.sendGesture({kind: "lasso", points});
    },

    gestureBox() {
        return document.querySelector("#lasso-gesture textarea, #lasso-gesture input");
    },

    // Write the gesture or focus area into its hidden box so Gradio reads it, then press the hidden button.
    sendGesture(gesture, boxId = "lasso-gesture", sendId = "lasso-send") {
        const box = document.querySelector(`#${boxId} textarea, #${boxId} input`);
        const send = document.getElementById(sendId);
        if (!box || !send) {
            console.warn(`SketchLoop could not send to ${boxId}, since the page has no such box or send button.`);
            return;
        }
        box.value = JSON.stringify(gesture);
        box.dispatchEvent(new Event("input", {bubbles: true}));
        (send.tagName === "BUTTON" ? send : send.querySelector("button"))?.click();
    },

    // Keep the focus area drawn over the camera view, on a layer that lets the pointer through to the video and its controls.
    syncFocusLayer() {
        const webcam = document.getElementById("webcam");
        if (!webcam) return;
        let layer = webcam.querySelector("canvas.focus-layer");
        if (!layer) {
            layer = document.createElement("canvas");
            layer.className = "focus-layer";
            webcam.addEventListener("pointerdown", event => this.beginFocus(event));
            webcam.addEventListener("pointermove", event => this.extendFocus(event));
            webcam.addEventListener("pointerup", event => this.endFocus(event));
            webcam.addEventListener("pointercancel", () => { this.focusDrag = null; this.drawFocus(); });
            webcam.addEventListener("contextmenu", event => this.clearFocus(event));
            webcam.style.position = "relative";
            webcam.appendChild(layer);
        }
        // Resizing clears the canvas, so resize only when the box changed.
        const box = webcam.getBoundingClientRect();
        if (layer.width !== Math.round(box.width) || layer.height !== Math.round(box.height)) {
            Object.assign(layer, {width: Math.round(box.width), height: Math.round(box.height)});
        }

        // Forget a sent area once the server answered, which empties the change box, or after a few seconds without an answer.
        const change = document.querySelector("#focus-area-change textarea, #focus-area-change input");
        if (this.focusSent && (change?.value === "" || Date.now() - this.focusSent.at > 5000)) this.focusSent = null;
        this.drawFocus();
    },

    // Find where the turned frame shows on screen. The video fits its box and is turned by the rotation class around its
    // center, so a quarter turn swaps the shown sides.
    frameBox() {
        const webcam = document.getElementById("webcam");
        const video = webcam?.querySelector("video");
        if (!video?.videoWidth || !video.offsetWidth) return null;
        const degrees = Number([...webcam.classList].find(name => name.startsWith("rotate-"))?.slice(7) ?? 0);
        const scale = Math.min(video.offsetWidth / video.videoWidth, video.offsetHeight / video.videoHeight);
        let [width, height] = [video.videoWidth * scale, video.videoHeight * scale];
        if (degrees % 180) [width, height] = [height, width];
        const box = video.getBoundingClientRect();
        return {left: box.left + (box.width - width) / 2, top: box.top + (box.height - height) / 2, width, height};
    },

    // Map a pointer to fractions of the turned frame, kept inside it.
    toFramePoint(event, box) {
        const clamp = value => Math.min(Math.max(value, 0), 1);
        return [clamp((event.clientX - box.left) / box.width), clamp((event.clientY - box.top) / box.height)];
    },

    // Draw the area being dragged, else the one sent, else the shared one, dashed in indigo over a white line so it reads
    // on any picture.
    drawFocus() {
        const layer = document.querySelector("#webcam canvas.focus-layer");
        if (!layer) return;
        const context = layer.getContext("2d");
        context.clearRect(0, 0, layer.width, layer.height);
        const area = this.focusDrag ? this.spanFocus(this.focusDrag) : this.currentFocus();
        const box = this.frameBox();
        if (!area || !box) return;
        const origin = layer.getBoundingClientRect();
        const rectangle = [box.left - origin.left + area[0] * box.width, box.top - origin.top + area[1] * box.height,
                           area[2] * box.width, area[3] * box.height];
        for (const [dash, strokeStyle, lineWidth] of [[[], "rgba(255, 255, 255, 0.8)", 5], [[10, 7], "#4f46e5", 3]]) {
            context.setLineDash(dash);
            Object.assign(context, {strokeStyle, lineWidth});
            context.strokeRect(...rectangle);
        }
    },

    // The area last sent, else the shared one, or null when there is none.
    currentFocus() {
        if (this.focusSent) return this.focusSent.area;
        try {
            return JSON.parse(document.querySelector("#focus-area textarea, #focus-area input")?.value || "null");
        } catch {
            return null;
        }
    },

    // Turn a drag's two corners into x, y, width, and height, rounded so they still fit in the frame.
    spanFocus(drag) {
        const round = value => Math.round(value * 10000) / 10000;
        const [left, right] = [drag.start[0], drag.end[0]].sort((first, second) => first - second).map(round);
        const [top, bottom] = [drag.start[1], drag.end[1]].sort((first, second) => first - second).map(round);
        return [left, top, round(right - left), round(bottom - top)];
    },

    // Only a left press on the video starts a drag, so Gradio's own webcam controls keep working.
    beginFocus(event) {
        const box = this.frameBox();
        if (event.button !== 0 || event.target.tagName !== "VIDEO" || !box) return;
        event.target.setPointerCapture(event.pointerId);
        const point = this.toFramePoint(event, box);
        this.focusDrag = {start: point, end: point, box};
        event.preventDefault();
    },

    extendFocus(event) {
        if (!this.focusDrag) return;
        this.focusDrag.end = this.toFramePoint(event, this.focusDrag.box);
        this.drawFocus();
    },

    // A drag too small to frame a sheet, such as a click, changes nothing.
    endFocus(event) {
        const drag = this.focusDrag;
        if (!drag) return;
        drag.end = this.toFramePoint(event, drag.box);
        this.focusDrag = null;
        const area = this.spanFocus(drag);
        if (area[2] < 0.05 || area[3] < 0.05) this.drawFocus();
        else this.requestFocus(area);
    },

    // Ask before a change restarts an open drawing, which the locked experiment name marks, then send it, or null to clear.
    requestFocus(area) {
        const open = document.querySelector("#experiment-name.locked-field");
        const message = "Changing the focus area finishes this drawing and starts a new one in the same experiment. Continue?";
        if (open && !window.confirm(message)) {
            this.drawFocus();
            return;
        }
        this.focusSent = {area, at: Date.now()};
        this.markReorienting();
        this.drawFocus();
        this.sendGesture(area, "focus-area-change", "focus-area-send");
    },

    // A right click on the video clears the area, asking like a drag, and never opens the browser's menu there.
    clearFocus(event) {
        if (event.target.tagName !== "VIDEO") return;
        event.preventDefault();
        if (!this.focusDrag && this.currentFocus()) this.requestFocus(null);
    },

    // Soften the sketch view while its framing changes, as after a new orientation, rotation, or focus area, until the next
    // picture arrives, so the jump reads as one smooth change.
    markReorienting() {
        const view = document.getElementById("study-sketch-view");
        if (!view || this.reducedMotion()) return;
        const shownSource = view.querySelector("img")?.currentSrc;
        view.classList.add("reorienting");
        clearInterval(this.reorientWatch);
        const startedAt = Date.now();
        this.reorientWatch = setInterval(() => {
            const changed = view.querySelector("img")?.currentSrc !== shownSource;
            if ((changed && Date.now() - startedAt > 250) || Date.now() - startedAt > 2500) {
                view.classList.remove("reorienting");
                clearInterval(this.reorientWatch);
            }
        }, 60);
    },

    // Show a pencil, a camera, and a file beside the sketch, camera, and sketch file labels instead of Gradio's picture icon.
    syncLabelIcons() {
        const icons = {
            "study-sketch-view": "<path d='M17 3a2.828 2.828 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5L17 3z'/>",
            "webcam": "<path d='M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z'/><circle cx='12' cy='13' r='4'/>",
            "sketch-file": "<path d='M13 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z'/><polyline points='13 2 13 9 20 9'/>",
        };
        Object.entries(icons).forEach(([id, shapes]) => {
            const svg = document.querySelector(`#${id} > label[data-testid="block-label"] svg`);
            if (!svg || svg.dataset.icon === id) return;
            svg.innerHTML = shapes;
            svg.dataset.icon = id;
        });
    },

    // Give the sketch view the shape of the image it shows, so its frame fits the canvas with no empty bands.
    syncSketchAspect() {
        const view = document.getElementById("study-sketch-view");
        const image = view?.querySelector("img");
        if (!image?.naturalWidth) return;
        const aspect = (image.naturalWidth / image.naturalHeight).toFixed(3);
        if (view.style.getPropertyValue("--sketch-aspect") !== aspect) view.style.setProperty("--sketch-aspect", aspect);
    },

    // Put a help icon on the sketch view that opens the participant's status in a popup, closed by a second press, Escape,
    // or a press elsewhere, and in debug the sketching light under it, named in a small popup on hover.
    syncHelp() {
        const view = document.getElementById("study-sketch-view");
        if (!view || view.querySelector(".help-button")) return;
        const button = document.createElement("button");
        const popup = document.createElement("div");
        Object.assign(button, {type: "button", className: "help-button", textContent: "?"});
        button.setAttribute("aria-label", "Help");
        button.setAttribute("aria-expanded", "false");
        Object.assign(popup, {id: "help-popup", className: "help-popup", hidden: true});
        const lamp = document.createElement("span");
        Object.assign(lamp, {className: "sketching-lamp", tabIndex: 0, hidden: true});
        lamp.dataset.tip = "Sketching indicator";
        lamp.dataset.state = "off";
        lamp.setAttribute("role", "img");
        lamp.setAttribute("aria-label", "Sketching indicator, off");
        popup.setAttribute("role", "status");
        const toggle = open => {
            popup.hidden = !open;
            button.setAttribute("aria-expanded", String(open));
        };
        button.addEventListener("click", event => {
            event.stopPropagation();
            toggle(popup.hidden);
        });
        document.addEventListener("pointerdown", event => {
            if (!popup.hidden && !popup.contains(event.target) && event.target !== button) toggle(false);
        });
        document.addEventListener("keydown", event => event.key === "Escape" && toggle(false));
        view.append(button, lamp, popup);
        this.shownStatus = null;
        this.shownSketching = null;
    },

    // Fill the Suggest button with the next suggestion's progress and show the ready count, such as 7/10, on it. The fill
    // glides forward and drops back at once when the next suggestion starts, so it never seems to run backwards.
    showProgress() {
        const button = document.getElementById("another-suggestion");
        const data = document.querySelector("#candidate-progress [data-ready]");
        const ready = data?.dataset.ready ?? "";
        const percent = Number(data?.dataset.progress || 0);
        const resets = data?.dataset.resets ?? "";
        if (!button || button.dataset.progressKey === `${ready} ${percent} ${resets}`) return;
        const grew = resets && button.dataset.resets && Number(resets) > Number(button.dataset.resets);
        if (grew && Date.now() - (this.resetPlayedAt ?? 0) > 5000) this.playReset();
        if (grew) this.resetPlayedAt = 0;
        button.dataset.resets = resets;
        const previous = parseFloat(button.style.getPropertyValue("--fill")) || 0;
        button.classList.toggle("snap", percent < previous);
        button.style.setProperty("--fill", `${percent}%`);
        button.dataset.ready = ready;
        button.dataset.progressKey = `${ready} ${percent} ${resets}`;
    },

    // Play one rewind on the Suggest button whenever the suggestions start over, the same whether the experimenter pressed
    // Reset Suggestions or the sketch changed too much, so every tab sees each reset alike.
    playReset() {
        this.resetPlayedAt = Date.now();
        const button = document.getElementById("another-suggestion");
        if (!button) return;
        button.classList.remove("resetting");
        void button.offsetWidth;
        button.classList.add("resetting");
        clearTimeout(button.resetTimer);
        button.resetTimer = setTimeout(() => button.classList.remove("resetting"), 900);
    },

    // Show the sketching lamp only when the page has its hidden state, which it has in debug, and light it green while
    // that state says the camera sees the person drawing.
    showSketching() {
        const lamp = document.querySelector("#study-sketch-view .sketching-lamp");
        const source = document.getElementById("sketching-light");
        if (lamp) lamp.hidden = !source;
        const state = source?.querySelector("[data-sketching]")?.dataset.sketching ?? "off";
        if (!lamp || state === this.shownSketching) return;
        this.shownSketching = state;
        lamp.dataset.state = state;
        lamp.setAttribute("aria-label", `Sketching indicator, ${state}`);
    },

    // Fill the help popup with the participant's status.
    showHelp() {
        const popup = document.getElementById("help-popup");
        const status = document.querySelector("#participant-status .prose")?.textContent.trim() ?? "";
        if (!popup || status === this.shownStatus) return;
        this.shownStatus = status;
        popup.textContent = status;
    },

    // Show a current problem as a red popup in the bottom corner away from the sidebar until it clears or is closed, and again
    // when it changes.
    showProblem() {
        const problem = document.querySelector("#capture-notice .prose")?.textContent.trim() ?? "";
        if (problem === this.shownProblem) return;
        this.shownProblem = problem;
        let popup = document.getElementById("problem-popup");
        if (!popup) {
            popup = Object.assign(document.createElement("div"), {id: "problem-popup", hidden: true});
            popup.setAttribute("role", "alert");
            const close = Object.assign(document.createElement("button"), {type: "button", textContent: "\u00d7"});
            close.setAttribute("aria-label", "Close");
            close.addEventListener("click", () => { popup.hidden = true; });
            popup.append(document.createElement("p"), close);
            (document.querySelector(".gradio-container") ?? document.body).append(popup);
        }
        popup.querySelector("p").textContent = problem;
        popup.hidden = !problem;
    },

    // Copy the hidden status into the help popup, the hidden problem into its popup, the hidden progress onto the Suggest
    // button, and the hidden sketching state onto its lamp, each only when it changed, so none flickers, and animate a
    // pressed Reset Suggestions at once, and let a warning be dismissed for this page.
    watchStatus() {
        // Play the reset animation as soon as Reset Suggestions is pressed, before the server answers, and let the count
        // that follows within a few seconds pass without playing it again. A disabled button gets no click.
        document.addEventListener("click", event => {
            if (event.target.closest?.("#reset-suggestions")) this.playReset();
            const closeWarning = event.target.closest?.("#stand-in-warnings .dismiss-warning");
            if (closeWarning) closeWarning.closest("#stand-in-warnings").hidden = true;
        });

        new MutationObserver(() => {
            this.syncHelp();
            this.syncLabelIcons();
            this.showProgress();
            this.showHelp();
            this.showSketching();
            this.showProblem();
        }).observe(document.body, {subtree: true, childList: true, characterData: true});
    },

    // Send the Guidance prompt on Enter, as a chat box does, and keep Shift+Enter for a new line. Gradio does the reverse
    // in a box of several lines, on keypress, so its handler never sees either key: Enter presses the Send button, and
    // Shift+Enter types its new line. The window hears each key first, before Gradio's own listeners. A key that
    // finishes typing in an input method is left alone.
    sendGuidanceOnEnter() {
        for (const type of ["keydown", "keypress"]) {
            window.addEventListener(type, event => {
                const box = event.target.closest?.("#guidance-prompt textarea");
                if (!box || event.key !== "Enter" || event.isComposing) return;
                event.stopImmediatePropagation();
                if (event.shiftKey) return;
                event.preventDefault();
                if (type === "keydown") box.closest("#guidance-prompt").querySelector(".submit-button")?.click();
            }, true);
        }
    },

    // Follow the Camera control and the page's other state on one timer.
    watchWebcam() {
        setInterval(() => {
            this.syncCameraMode();
            this.syncThemeControls();
            this.syncSidebarControls();
            this.syncSettingsMenu();
            this.syncSketchAspect();
            this.syncLassoLayer();
            this.syncFocusLayer();
        }, 500);
    },
};

// Gradio adds this script after the page's load event, so start watching now.
window.sketchloop.initializeTheme();
window.sketchloop.initializeSidebar();
window.sketchloop.watchWebcam();
window.sketchloop.watchStatus();
window.sketchloop.sendGuidanceOnEnter();
