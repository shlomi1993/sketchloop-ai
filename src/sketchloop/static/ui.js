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

    // After a reload during a study drawing, close the open experimenter panel once, when the webcam streams.
    closePanelWhenStreaming() {
        if (this.panelClosed || !document.querySelector(".close-panel-when-streaming")) return;
        const webcam = document.getElementById("webcam");
        if (!webcam?.offsetParent || !webcam.querySelector('[title="stop recording"]')) return;
        document.querySelector("#experimenter > button")?.click();
        this.panelClosed = true;
    },

    // Start the stream each time the webcam input becomes visible, including the first time.
    watchWebcam() {
        let wasVisible = false;
        setInterval(() => {
            const isVisible = Boolean(document.getElementById("webcam")?.offsetParent);
            if (isVisible && !wasVisible) this.startWebcam();
            wasVisible = isVisible;
            this.closePanelWhenStreaming();
            this.syncThemeControls();
        }, 500);
    },
};

// Gradio adds this script after the page's load event, so start watching now.
window.sketchloop.initializeTheme();
window.sketchloop.watchWebcam();
