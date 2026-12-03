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
        const waiting = document.querySelector("#participant-status.lasso-pending");
        if (this.sent && !waiting && (this.gestureBox()?.value === "" || Date.now() - this.sent.at > 5000)) {
            this.sent = null;
            this.drawLasso(layer);
        }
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

    // Draw the sent outline and the one being dragged, dashed in indigo so neither looks like pencil.
    drawLasso(layer) {
        const context = layer.getContext("2d");
        context.clearRect(0, 0, layer.width, layer.height);
        Object.assign(context, {strokeStyle: "#4f46e5", lineWidth: 3, lineCap: "round", lineJoin: "round"});
        context.setLineDash([10, 7]);
        for (const [path, closed] of [[this.sent?.screen, true], [this.lasso?.screen, false]]) {
            if (!path?.length) continue;
            context.beginPath();
            context.moveTo(...path[0]);
            path.slice(1).forEach(point => context.lineTo(...point));
            if (closed) context.closePath();
            context.stroke();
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
            this.drawLasso(layer);
            this.sendGesture({kind: "click", x, y});
            return;
        }
        const step = Math.ceil(lasso.points.length / 1000);
        const points = lasso.points.filter((point, index) => index % step === 0);
        this.sent = {screen: lasso.screen, at: Date.now()};
        this.drawLasso(layer);
        this.sendGesture({kind: "lasso", points});
    },

    gestureBox() {
        return document.querySelector("#lasso-gesture textarea, #lasso-gesture input");
    },

    // Write the gesture into the hidden box so Gradio reads it, then press the hidden button.
    sendGesture(gesture) {
        const box = this.gestureBox();
        const send = document.getElementById("lasso-send");
        if (!box || !send) {
            console.warn("SketchLoop could not send the gesture, since the page has no gesture box or send button.");
            return;
        }
        box.value = JSON.stringify(gesture);
        box.dispatchEvent(new Event("input", {bubbles: true}));
        (send.tagName === "BUTTON" ? send : send.querySelector("button"))?.click();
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
        }, 500);
    },
};

// Gradio adds this script after the page's load event, so start watching now.
window.sketchloop.initializeTheme();
window.sketchloop.watchWebcam();
