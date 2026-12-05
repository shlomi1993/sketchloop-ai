// Start the webcam stream on load and whenever it is shown again, since Gradio cannot do it itself.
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
    // Press Gradio's grant and record controls until the stream runs. Recheck the selectors after Gradio upgrades.
    startWebcam(attemptsLeft = 80) {
        const webcam = document.getElementById("webcam");
        if (!webcam || webcam.querySelector('[title="stop recording"]')) return;

        // Wait longer after a grant, so the permission prompt is not asked for twice.
        const grant = webcam.querySelector('[title="grant webcam access"] button');
        const record = webcam.querySelector('[title="start recording"]')?.closest("button");
        (grant ?? record)?.click();
        if (attemptsLeft > 0) setTimeout(() => this.startWebcam(attemptsLeft - 1), grant ? 1000 : 250);
    },

    // Keep a lasso layer over the sketch image only while ui.py marks the view with the lasso class.
    syncLassoLayer() {
        const view = document.getElementById("study-sketch-view");
        const image = view?.querySelector("img");
        let layer = view?.querySelector("canvas.lasso-layer");
        if (!view?.classList.contains("lasso") || !image) {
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
        if (event.button !== 0 || this.lasso) return;
        layer.setPointerCapture(event.pointerId);
        const point = this.toSketchPixel(event, layer);
        this.lasso = {screen: [[event.offsetX, event.offsetY]], points: point ? [point] : [], reach: 0};
        event.preventDefault();
    },

    // Extend the dragged path, or show a pointer over a colored piece so the person sees it can be clicked away.
    extendLasso(event, layer) {
        const lasso = this.lasso;
        if (!lasso) {
            layer.style.cursor = this.isOverPiece(event, layer) ? "pointer" : "crosshair";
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
        const open = document.querySelector("#experimenter .locked-field");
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

    // Fade the participant's status in whenever its words change, so a new line is noticed without a jump.
    watchStatus() {
        let shown = null;
        new MutationObserver(() => {
            const status = document.getElementById("participant-status");
            const text = status?.textContent.trim();
            if (!status || text === shown) return;
            shown = text;
            status.classList.remove("status-changed");
            void status.offsetWidth;
            status.classList.add("status-changed");
        }).observe(document.body, {subtree: true, childList: true, characterData: true});
    },

    // Start the stream each time the webcam input becomes visible, including the first time, unless the page settings
    // leave recording to the person.
    watchWebcam() {
        let wasVisible = false;
        setInterval(() => {
            const isVisible = Boolean(document.getElementById("webcam")?.offsetParent);
            if (isVisible && !wasVisible && window.sketchloopAutostartRecord !== false) this.startWebcam();
            wasVisible = isVisible;
            this.syncThemeControls();
            this.syncLassoLayer();
            this.syncFocusLayer();
        }, 500);
    },
};

// Gradio adds this script after the page's load event, so start watching now.
window.sketchloop.initializeTheme();
window.sketchloop.watchWebcam();
window.sketchloop.watchStatus();
