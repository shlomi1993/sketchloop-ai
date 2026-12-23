// The settings page. The server decides what each choice writes and what is wrong with it, and this page only shows it.

// Apply a saved color choice before anything is drawn, and follow the system until there is one.
const THEME_KEY = "sketchloop.theme";
function applyTheme(theme) {
    if (["light", "dark"].includes(theme)) document.documentElement.dataset.theme = theme;
}
try {
    applyTheme(localStorage.getItem(THEME_KEY));
} catch {
    // Without storage, the page follows the system.
}

const CHECK_DELAY_MS = 120;
const TOAST_MS = 3500;
const MAX_BUTTON_CHOICES = 3;  // Longer lists of choices are menus
const TIP_DELAY_MS = 250;  // Pointing for less than this is passing by
const TIP_GAP = 8;  // Pixels between a choice and its explanation, and around the window's edge
const MIN_AREA_SHARE = 0.08;  // Smaller drags on the picture are slips, not areas
const AREA_STEP = 0.02;  // Share of the picture an arrow key moves or resizes the area by

const state = {
    folder: "",
    files: new Map(),  // Each file by name as it is on disk, plus its unsaved choices in draft
    current: null,  // Name of the file on the page
    showErrors: false,  // Whether fields are marked, which starts at the first press of Save
    errors: {},
    checks: 0,  // Counts checks asked for, so a late reply is ignored
    camera: null,  // The live camera stream of the focus area
    openSections: new Set(["approach", "sketch", "drawing"]),  // Sections unfolded, at first those most files change
    isCustomPaper: false,  // Whether Custom was chosen, even while the size still matches a common paper
    pointed: null,  // Choice under the pointer, null for none
    mutedTip: null,  // Choice just pressed, whose explanation stays away until the pointer leaves it
    dragFrom: null,  // Where a drag on the focus area began
};

const find = selector => document.querySelector(selector);
const isSame = (first, second) => JSON.stringify(first) === JSON.stringify(second);
const isChanged = file => !isSame(file.form, file.draft);
const currentFile = () => state.files.get(state.current);

// A listed setting is named by its dotted key in the file, and any other by its field of the form.
const readField = (form, name) => name.includes(".") ? form.listed[name] : form[name];

// Build markup with every inserted value escaped, apart from markup this same function made.
class Markup extends String {}
function html(strings, ...values) {
    const show = value => {
        if (value instanceof Markup) return value;
        if (Array.isArray(value)) return value.map(show).join("");
        if (value === null || value === undefined || value === false) return "";
        return String(value).replace(/[&<>"']/g, character => `&#${character.charCodeAt(0)};`);
    };
    return new Markup(strings.reduce((text, part, index) => text + show(values[index - 1]) + part));
}

const CHAIR = new Markup(`<path d="M78 14l5 88M83 60h44M127 60l3 42M96 60l-1 34M78 14c10-5 12 2 13 10l3 36" fill="none"
    stroke="var(--wood)" stroke-width="3.5" stroke-linecap="round"/>`);
const METHODS = {
    image: {
        title: "Hidden images",
        words: "Images made from the sketch wait behind the paper. A lasso reveals them.",
        icon: html`<rect x="2" y="3" width="15" height="13" rx="2"/><path d="M2 13l4-4 4 4 2-2 5 4"/>`,
        picture: html`<path d="M110 16c34-7 60 22 49 50s-50 50-74 32-12-76 25-82z" fill="var(--card)" stroke="var(--pencil)"
            stroke-width="2.5" stroke-dasharray="6 5"/><path d="M83 60h44l-2 9H84zM83 67l4 35M127 66l5 36M122 69l1 30M94 30h32l1 30H97z"
            fill="color-mix(in srgb, var(--pencil) 30%, transparent)" stroke="var(--pencil)" stroke-width="3"
            stroke-linejoin="round"/>${CHAIR}`,
    },
    guide: {
        title: "Online AI guide",
        words: "Claude or Codex watches the paper and suggests what to draw next.",
        icon: html`<path d="M3 16l1-4L13 3l3 3-9 9z"/>`,
        picture: html`<rect x="46" y="8" width="104" height="104" rx="6" fill="var(--card)"/>${CHAIR}<path
            d="M92 36h33M93 48h33M126 22l1 38M84 84h44" fill="none" stroke="var(--pencil)" stroke-width="3"
            stroke-dasharray="5 6" stroke-linecap="round"/><g transform="translate(129 83) rotate(52)"><path d="M0 0l-8-17H8z"
            fill="var(--wood)"/><path d="M-8-17H8v-50H-8z" fill="var(--pencil)"/><path d="M-8-67H8v-9H-8z" fill="var(--accent)"/></g>`,
    },
    fake: {
        title: "Test shapes",
        words: "Simple shapes for trying the page. No model is loaded.",
        icon: html`<path d="M9.5 3l7 13h-14z"/>`,
        picture: html`<circle cx="64" cy="64" r="27" fill="var(--accent)" opacity=".85"/><path d="M111 28l28 54H83z"
            fill="var(--pencil)"/><rect x="124" y="46" width="42" height="42" rx="5" fill="none" stroke="var(--wood)"
            stroke-width="4"/>`,
    },
};
const TABLE_PICTURE = html`<svg viewBox="0 0 120 90" aria-hidden="true"><path d="M0 0h120v90H0z" fill="#8d7b6c"/>
    <path d="M0 28h120M0 60h120" stroke="#7d6c5e"/><path d="M27 9l66-2 5 71-74 2z" fill="#fff"/>
    <path d="M50 22l2 44M52 45h19M71 45l2 21M59 45v18M50 22c5-3 6 1 7 5l2 18" fill="none" stroke="#4a5259" stroke-width="1.6"/>
    <rect x="104" y="20" width="4" height="34" rx="2" fill="#f0562b" transform="rotate(12 106 37)"/></svg>`;

// Ask the server, and turn any refusal into an error whose message the page can show.
async function ask(path, request) {
    const options = request && {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(request)};
    let reply;
    try {
        reply = await fetch(path, options);
    } catch {
        throw new Error("The settings page was stopped. Run sketchloop config again.");
    }
    const data = await reply.json();
    if (!reply.ok) throw new Error(data.problem);
    return data;
}

function showToast(text) {
    find("#toast").textContent = text;
    clearTimeout(showToast.timer);
    showToast.timer = setTimeout(() => find("#toast").textContent = "", TOAST_MS);
}

// Keep a file as the server sent it, with its unsaved choices only when they still belong to the same version.
function keepFile(file, draft = file.form) {
    state.files.set(file.name, {...file, draft: structuredClone(draft)});
}

// Keep a file just written, which is now the last modified and so the first in the list.
function keepWrittenFile(file, draft) {
    state.files.delete(file.name);
    const others = state.files;
    state.files = new Map();
    keepFile(file, draft);
    others.forEach((other, name) => state.files.set(name, other));
}

// Read every file again, as when the person returns from editing one elsewhere. Unsaved choices stay.
async function loadState(isRefresh = false) {
    const loaded = await ask("/api/state");
    const before = state.files;

    // Leave the page alone when nothing changed, since drawing it again would swallow a click made on the way back.
    const isFresh = before.size === loaded.files.length && loaded.files.every(file =>
        before.get(file.name)?.version === file.version);
    if (isRefresh && isFresh) return;

    Object.assign(state, {folder: loaded.folder, defaultRunsDir: loaded.defaultRunsDir});
    const {engines, guides, listed, paper, defaults} = loaded;
    Object.assign(state, {engines, guides, listed, paper, defaults});
    state.files = new Map();
    for (const file of loaded.files) {
        const old = before.get(file.name);
        if (old?.form && isChanged(old)) state.files.set(file.name, old);
        else keepFile(file);
    }

    // Keep the open file open. None is at first, so the person chooses which one to change.
    if (!state.files.has(state.current)) state.current = null;
    render();
}

const findGuide = key => state.guides.find(guide => guide.key === key);
const isTemporary = form => form.temporary_runs || form.method === "guide";

// Controls. Each has the form field's name as its id, so focus returns to it when the page is drawn again.
// Each choice is its value, its name, and what it means when the name does not say it, which a tip shows: one for each
// button, and a list for a menu.
function makeTip(lines) {
    const told = lines.filter(([, words]) => words);
    return told.length > 0 && html`data-tip="${JSON.stringify(told)}"`;
}
const segments = (name, value, choices, title, isFixed = false) => html`<div class="segments" role="group" aria-label="${title}">${
    choices.map(([choice, label, words]) => html`<button id="${name}-${choice}" data-field="${name}" data-value="${choice}"
        ${makeTip([["", words]])} ${words && html`aria-description="${words}"`} aria-pressed="${choice === value}"
        ${isFixed && "disabled"}>${label}</button>`)}</div>`;
const toggle = (name, isOn, label, isFixed = false) => html`<input type="checkbox" role="switch" class="switch" id="${name}"
    data-field="${name}" aria-label="${label}" ${isOn && "checked"} ${isFixed && "disabled"}>`;
const textField = (name, value, label, example = "") => html`<input type="text" id="${name}" data-field="${name}"
    value="${value}" aria-label="${label}" aria-describedby="${name}-error" placeholder="${example}" autocomplete="off">`;
const textArea = (name, value, label, example = "") => html`<textarea id="${name}" data-field="${name}" rows="4"
    aria-label="${label}" aria-describedby="${name}-error" placeholder="${example}">${value}</textarea>`;
const numberField = (name, value, label, {step, unit}) => html`<div class="amount"><input type="number" id="${name}"
    data-field="${name}" value="${value}" step="${step}" min="0" aria-label="${label}" aria-describedby="${name}-error">
    <span>${unit}</span></div>`;
const option = (value, label, chosen) => html`<option value="${value}" ${value === chosen && "selected"}>${label}</option>`;

const RESET_ICON = html`<svg class="icon" viewBox="0 0 19 19" aria-hidden="true">
    <path d="M4 3.5v4h4M4.4 7.5a6 6 0 1 1-.6 4"/></svg>`;

// One setting: its name, what it does, and its control, with a button beside it that takes back an unsaved change. The
// button shows only after one. A fixed setting is gray.
function setting(name, title, words, control, isFixed = false) {
    const reset = html`<button class="reset" id="${name}-reset" data-reset="${name}" data-title="${title}">${RESET_ICON}</button>`;
    const looks = [String(control).includes('role="switch"') && "has-switch", isFixed && "fixed",
        ["runs_dir", "initial_prompt"].includes(name) && "wide"];
    return html`<div class="setting ${looks.filter(Boolean).join(" ")}"><div><h3>${title}</h3>${words && html`<p>${words}</p>`}</div>
        <div class="control"><div class="value">${!isFixed && reset}${control}</div>
        <div class="error" id="${name}-error"></div></div></div>`;
}

function imageSettings(form) {
    const kinds = [["sketch-to-image", "Full images", "A picture of the whole object, made over the sketch. The study uses it."],
        ["sketch-to-lines", "Line drawings", "Lines like a pencil's, which continue the sketch."]];
    const kind = setting("kind", "What to make", "", segments("kind", form.kind, kinds, "What to make"));

    // Line drawings have one engine and speed of their own, so both show their defaults in gray. The choices for full
    // images stay in the draft for when the person switches back.
    const isFixed = form.kind === "sketch-to-lines";
    const {engine: chosenEngine, mode} = isFixed ? state.defaults : form;

    // A file can name an engine the page does not offer, which stays chosen until the person picks another.
    const engine = state.engines.find(engine => engine.key === chosenEngine);
    const menu = html`<select id="engine" data-field="engine" aria-label="Image engine"
        ${makeTip(state.engines.map(({label, words}) => [label, words]))} ${isFixed && "disabled"}>
        ${state.engines.map(({key, label}) => option(key, label, chosenEngine))}
        ${!engine && option(chosenEngine, chosenEngine, chosenEngine)}
        </select>`;
    const modes = [["", "Automatic", "Quality on a GPU, Fast on a CPU."],
        ["fast", "Fast", "4 steps per image. Rougher, and about 4 times quicker than Quality."],
        ["quality", "Quality", "20 steps per image. Cleaner, and slower."]];
    return html`${kind}${setting("engine", "Image engine", isFixed ? "Line drawings always use this one." : engine?.note, menu,
        isFixed)}
        ${engine?.hasMode && setting("mode", "Speed", isFixed && "Line drawings are always made the fast way.",
            segments("mode", mode, modes, "Speed", isFixed), isFixed)}
        ${state.listed.filter(({group, engines}) => group === METHODS.image.title && (!engines || engines.includes(chosenEngine)))
            .map(item => listedSetting(isFixed ? state.defaults : form, item, isFixed && "Line drawings always use Automatic."))}
        ${setting("propose_areas", "Circle the next part",
            "Each pause in drawing circles and reveals the part the hidden image adds next, without a lasso.",
            toggle("propose_areas", form.propose_areas, "Circle the next part"))}`;
}

function guideSettings(form) {
    const guide = findGuide(form.guide);
    const model = guide?.models.find(model => model.name === form.guide_model);
    const chosen = `${form.guide}:${form.guide_model}`;
    const groups = state.guides.map(guide => html`<optgroup label="${guide.name}">
        ${guide.models.map(model => option(`${guide.key}:${model.name}`, model.label, chosen))}</optgroup>`);
    const menu = html`<select id="guide_model" data-field="guide_model" aria-label="Model" aria-describedby="guide_model-error">
        ${groups}${!model && option(chosen, form.guide_model, chosen)}</select>`;
    return html`${setting("guide_model", "Model", model?.note ?? "Not in the list of models.", menu)}
        <p class="warning">${guide?.warning}</p>`;
}

function sketchSettings(form) {
    const sources = [["webcam", "Webcam"], ["file", "File"]];
    const papers = [["landscape", "Landscape"], ["portrait", "Portrait"]];
    const area = html`<div class="picker"><div class="camera" id="focus_area" tabindex="0" role="application"
        aria-label="Focus area, ${form.focus_area ? "set" : "the whole picture"}. Arrow keys move it, and with Shift they resize it.">
        ${TABLE_PICTURE}<video muted playsinline hidden></video><i hidden></i></div>
        <button class="link" id="show-camera" data-action="camera">${state.camera ? "Close camera" : "Open camera"}</button></div>`;
    return html`${setting("source", "Source", "", segments("source", form.source, sources, "Sketch source"))}
        ${setting("orientation", "Paper orientation", "", segments("orientation", form.orientation, papers, "Paper orientation"))}
        ${paperSettings(form)}
        ${setting("focus_area", "Focus area", "Drag around the paper, so nothing else on the table is seen.", area)}`;
}

function drawingSettings(form) {
    const conditions = [["ai", "With AI"], ["no_ai", "Without AI"]];
    const isGuide = form.method === "guide";
    const openDetails = form.open_drawing && html`<div class="details">
        ${setting("experiment", "Experiment name", "A code such as participant1_car, never a real name.",
            textField("experiment", form.experiment, "Experiment name"))}
        ${setting("condition", "Condition", "", segments("condition", form.condition, conditions, "Condition"))}
        ${setting("initial_prompt", "Initial prompt", "What will be drawn.", textArea("initial_prompt", form.initial_prompt, "Initial prompt", "a car, side view"))}</div>`;
    const runsDetails = !isTemporary(form) && html`<div class="details">
        ${setting("runs_dir", "Save drawings in", "The full path of a folder that Git ignores.",
            textField("runs_dir", form.runs_dir, "Save drawings in", state.defaultRunsDir))}</div>`;
    return html`${setting("open_drawing", "Autostart drawing", "Opens a drawing with your details when the server starts. For trials, not the study.",
            toggle("open_drawing", form.open_drawing, "Autostart drawing"))}${openDetails}
        ${setting("temporary_runs", "Delete everything when the server stops",
            isGuide ? "Always on with an online AI guide, since it is only for your own trials." : "For trials. Keep it off in the study.",
            toggle("temporary_runs", isTemporary(form), "Delete everything when the server stops", isGuide), isGuide)}
        ${runsDetails}`;
}

function developerSettings(form) {
    const shown = form.method === "guide" ? "Show what the guide sees" : "Show hidden images";
    return html`${setting("show_hidden_images", shown, "Below the experimenter controls.",
            toggle("show_hidden_images", form.show_hidden_images, shown))}
        ${setting("show_sketching_light", "Sketching light", "Turns green while the person draws.",
            toggle("show_sketching_light", form.show_sketching_light, "Sketching light"))}
        ${form.method === "image" && setting("show_outlines", "Suggestions as lines",
            "Circling an area shows thin lines to draw over, not a piece of the image.",
            toggle("show_outlines", form.show_outlines, "Suggestions as lines"))}`;
}

// The listed settings the other choices use, which are the only ones shown.
function findListed(form) {
    const engine = form.method === "image" && form.kind === "sketch-to-image" && form.engine;
    return state.listed.filter(({methods, engines}) => methods.includes(form.method) && (!engines || engines.includes(engine)));
}

const isPaperSide = key => key === state.paper.widthKey || key === state.paper.heightKey;
const findPaper = form => state.paper.sizes.find(({width, height}) =>
    width === form.listed[state.paper.widthKey] && height === form.listed[state.paper.heightKey]);

// Choose the paper by name. Only its proportions matter, so papers of the same shape are one choice.
function paperSettings(form) {
    const sides = state.listed.filter(({key}) => isPaperSide(key));
    const paper = !state.isCustomPaper && findPaper(form);
    const menu = html`<select id="paper" data-field="paper" aria-label="Paper size">
        ${state.paper.sizes.map(({label}) => option(label, label, paper?.label))}${option("custom", "Custom", paper ? "" : "custom")}</select>`;
    const words = paper ? `Drawings are ${paper.width} × ${paper.height} pixels, turned for a portrait sheet.`
        : "The long side is the width of a landscape sheet. Match the paper's proportions.";
    return html`${setting("paper", "Paper size", words, menu)}
        ${!paper && html`<div class="details">${sides.map(side => listedSetting(form, side))}</div>`}`;
}

// Show one listed setting, in gray when other words say why the person cannot change it. A few choices are buttons, and
// more are a menu.
function listedSetting(form, item, fixedWords = "") {
    const {key, title, choices, example} = item;
    const note = fixedWords || item.note;
    const isFixed = Boolean(fixedWords);
    const value = form.listed[key];
    const standard = state.defaults.listed[key];
    if (choices) {
        const named = choices.map(([choice, label, words]) => [JSON.stringify(choice), label, words]);
        const chosen = JSON.stringify(value);
        const control = named.length > 1 && named.length <= MAX_BUTTON_CHOICES
            ? segments(key, chosen, named, title, isFixed)
            : html`<select id="${key}" class="narrow" data-field="${key}" aria-label="${title}"
                ${makeTip(named.map(([, label, words]) => [label, words]))} ${isFixed && "disabled"}>
                ${named.map(([choice, label]) => option(choice, label, chosen))}</select>`;
        return setting(key, title, note, control, isFixed);
    }
    if (typeof standard === "boolean") return setting(key, title, note, toggle(key, value, title));
    if (typeof standard === "number") return setting(key, title, note, numberField(key, value, title, item));
    return setting(key, title, note, textField(key, value, title, example));
}

// One section that folds under its title. Its name keeps it open or closed when the page is drawn again.
const section = (name, title, settings) => html`<details class="card" data-section="${name}"
    ${state.openSections.has(name) && "open"}><summary><h2>${title}</h2><span class="changed"></span>
    <button class="link" id="${name}-defaults" data-defaults="${name}" hidden>Reset to defaults</button></summary>
    <div class="body">${settings}</div></details>`;

// The sections that hold only listed settings, in the order the server lists them. The others join the main sections.
function listedSections(form) {
    const items = findListed(form).filter(({group}) => group !== "Sketch" && group !== METHODS.image.title);
    return [...new Set(items.map(({group}) => group))].map(group =>
        section(group, group, items.filter(item => item.group === group).map(item => listedSetting(form, item))));
}

// Quote a path with anything a shell would treat specially. Double quotes work in cmd, PowerShell, and POSIX shells, so a
// Windows path with spaces copies right, and only a path holding a character they expand falls back to POSIX quoting.
function findCommand(name) {
    const path = `${state.folder}/${name}.toml`;
    if (/^[\w./:-]+$/.test(path)) return `sketchloop start --config ${path}`;
    if (!/["$`!%]/.test(path)) return `sketchloop start --config "${path}"`;
    return `sketchloop start --config '${path.replaceAll("'", `'\\''`)}'`;
}

function renderFiles() {
    find("#files").innerHTML = html`${[...state.files.values()].map(file => html`<button class="file" id="file-${file.name}"
        data-file="${file.name}" aria-current="${file.name === state.current}"><svg class="icon" viewBox="0 0 19 19"
        aria-hidden="true">${METHODS[file.draft?.method]?.icon ?? html`<path d="M9.5 4v7M9.5 15v.1"/>`}</svg>
        <span><b>${file.name}</b>${!file.draft && html`<small>Cannot be used</small>`}</span>
        ${isChanged(file) && html`<span class="unsaved" role="img" aria-label="Not saved"></span>`}</button>`)}`;
}

// Tell whether two forms hold the same value of a setting, where the paper is its two sides and a model has its guide.
function holdsSame(name, first, second) {
    const linked = {paper: [state.paper.widthKey, state.paper.heightKey], guide_model: ["guide", "guide_model"]};
    return (linked[name] ?? [name]).every(each => isSame(readField(first, each), readField(second, each)));
}

// Say a setting's value in a form in the words its control uses.
function describeValue(name, form) {
    if (name === "paper") return findPaper(form)?.label ?? "the saved size";
    const value = readField(form, name);
    if (name === "focus_area") return value ? "the saved area" : "the whole picture";
    if (name === "initial_prompt" && value) return "the saved prompt";
    if (typeof value === "boolean") return value ? "on" : "off";

    // A choice goes by the name on its button or in its menu.
    const written = name === "guide_model" ? `${form.guide}:${value}` : name.includes(".") ? JSON.stringify(value) : value;
    const controls = [...document.querySelectorAll(`[data-field="${CSS.escape(name)}"]`)];
    const choice = controls.flatMap(control => control.options ? [...control.options] : [control])
        .find(({tagName, dataset, value: own}) => tagName !== "INPUT" && (tagName === "BUTTON" ? dataset.value : own) === String(written));
    if (choice) return choice.textContent;

    const unit = state.listed.find(({key}) => key === name)?.unit ?? "";
    return `${value || value === 0 ? value : name === "runs_dir" ? state.defaultRunsDir : "empty"} ${unit}`.trim();
}

// The settings a section shows that differ from their defaults. The sides of a custom paper count once, as the paper.
const listChosen = card => [...card.querySelectorAll("[data-reset]")].map(button => button.dataset.reset)
    .filter(name => !isPaperSide(name) && !holdsSame(name, currentFile().draft, state.defaults));

// Update what follows every key press, without redrawing the fields.
function renderChanges() {
    const file = currentFile();
    const hasErrors = state.showErrors && Object.keys(state.errors).length > 0;
    renderFiles();
    find("#save-bar").hidden = !file?.draft || !isChanged(file);
    find("#save-note").textContent = hasErrors ? "Fix the marked fields first" : "Changes not saved";
    if (!file?.draft) return;

    // Offer the way back from each unsaved change, naming the saved value.
    for (const button of document.querySelectorAll("[data-reset]")) {
        const {reset: name, title} = button.dataset;
        const differs = !holdsSame(name, file.draft, file.form);
        button.classList.toggle("shown", differs);
        if (!differs) continue;
        const words = `Back to ${describeValue(name, file.form)}`;
        button.dataset.tip = JSON.stringify([["", words]]);
        button.setAttribute("aria-label", `${title}: ${words}`);
    }

    // Offer the way to the defaults for the whole file and for each section, with how many of its settings differ.
    find("#reset-file").disabled = isSame(file.draft, state.defaults);
    for (const card of document.querySelectorAll("[data-section]")) {
        const count = listChosen(card).length;
        card.querySelector(".changed").textContent = count ? `${count} not default` : "";
        card.querySelector("[data-defaults]").hidden = !count;
    }
    for (const field of document.querySelectorAll(".control .error")) {
        const name = field.id.replace("-error", "");
        field.textContent = (state.showErrors && state.errors[name]) || "";
        document.getElementById(name)?.setAttribute("aria-invalid", field.textContent !== "");
    }
}

// Ask the server which fields stop a save, unless something newer was asked meanwhile.
async function checkFields() {
    const file = currentFile();
    const number = ++state.checks;
    if (!file?.draft) return;

    if (!isChanged(file)) {
        state.errors = {};
        renderChanges();
        return;
    }
    try {
        const reply = await ask("/api/check", {form: file.draft});
        if (number !== state.checks) return;
        state.errors = reply.errors;
        renderChanges();
    } catch (error) {
        if (number === state.checks) showToast(error.message);
    }
}

function placeArea(area) {
    const box = find("#focus_area i");
    if (!box) return;

    box.hidden = !area;
    if (!area) return;

    const [left, top, width, height] = area.map(share => `${share * 100}%`);
    Object.assign(box.style, {left, top, width, height});
}

// Size and rotate the camera video so its visible frame fills the focus-area picker at every rotation.
function layoutCamera(video, rotation) {
    const picker = find("#focus_area");
    if (!picker) return;

    const swapped = rotation === 90 || rotation === 270;
    const rawWidth = video.videoWidth || 4;
    const rawHeight = video.videoHeight || 3;
    picker.style.aspectRatio = swapped ? `${rawHeight} / ${rawWidth}` : `${rawWidth} / ${rawHeight}`;
    video.classList.toggle("turned", rotation === 180);
    if (swapped) {
        Object.assign(video.style, {
            left: "50%", top: "50%", right: "auto", bottom: "auto",
            width: `${(rawWidth / rawHeight) * 100}%`,
            height: `${(rawHeight / rawWidth) * 100}%`,
            transform: `translate(-50%, -50%) rotate(${rotation}deg)`,
        });
    } else {
        Object.assign(video.style, {left: "", top: "", right: "", bottom: "", width: "", height: "", transform: ""});
    }
}

// Show the live camera in the focus area, turned as the drawing page turns it.
function attachCamera() {
    const video = find("#focus_area video");
    if (!video || !state.camera) return;

    const draft = currentFile().draft;
    const configured = draft.listed?.["ui.rotation"];
    const rotation = configured === "" || configured == null ? (draft.source === "webcam" ? 180 : 0) : Number(configured);
    video.srcObject = state.camera;
    video.hidden = false;
    layoutCamera(video, rotation);
    video.onloadedmetadata = () => layoutCamera(video, rotation);
    video.play().catch(() => {});
}

function stopCamera() {
    state.camera?.getTracks().forEach(track => track.stop());
    state.camera = null;
}

// Show what a choice means under it, or above it when there is no room below.
function showTip(choice) {
    const tip = find("#tip");
    const lines = JSON.parse(choice.dataset.tip);
    tip.innerHTML = html`${lines.map(([label, words]) => html`<p>${label && html`<b>${label}</b><br>`}${words}</p>`)}`;
    tip.hidden = false;
    const box = choice.getBoundingClientRect();
    const left = Math.min(box.left + (box.width - tip.offsetWidth) / 2, innerWidth - tip.offsetWidth - TIP_GAP);
    const below = box.bottom + TIP_GAP;
    const hasRoom = below + tip.offsetHeight + TIP_GAP <= innerHeight;
    const top = hasRoom ? below : Math.max(TIP_GAP, box.top - TIP_GAP - tip.offsetHeight);
    Object.assign(tip.style, {left: `${Math.max(TIP_GAP, left)}px`, top: `${top}px`});
}

function hideTip() {
    clearTimeout(planTip.timer);
    state.pointed = null;
    find("#tip").hidden = true;
}

// Hide the last tip at once, and show the choice's own after a moment, so passing by shows nothing.
function planTip(choice) {
    hideTip();
    state.pointed = choice;
    if (choice) planTip.timer = setTimeout(() => choice.isConnected && showTip(choice), TIP_DELAY_MS);
}

function watchTips() {
    // Follow the pointer's own moves, since scrolling and drawing the page again also bring choices under it.
    document.addEventListener("pointermove", event => {
        const choice = event.target.closest("[data-tip]");
        if (choice && choice.id === state.mutedTip) return;
        state.mutedTip = null;
        if (choice !== state.pointed) planTip(choice);
    });
    document.addEventListener("pointerdown", event => {
        state.mutedTip = event.target.closest("[data-tip]")?.id ?? null;
        hideTip();
    });

    // The keyboard shows a tip at once, and Escape or scrolling puts it away. A press also returns focus to its choice when
    // the page is drawn again, which is not the keyboard.
    document.addEventListener("focusin", ({target}) => {
        if (target.matches("[data-tip]:focus-visible") && target.id !== state.mutedTip) showTip(target);
    });
    document.addEventListener("focusout", hideTip);
    document.addEventListener("keydown", event => event.key === "Escape" && hideTip());
    document.addEventListener("scroll", hideTip, true);
}

function render() {
    hideTip();
    const file = currentFile();
    const focused = document.activeElement?.id;
    const scrolled = find("#scroll").scrollTop;
    const page = find("#page");

    // Without an open file, say what to do next.
    if (!file) {
        const [title, words] = state.files.size
            ? ["Choose a settings file", "Open one from the list to see and change its settings, or create a new one."]
            : ["No settings files yet", `Create the first one in ${state.folder}. It starts from the defaults.`];
        page.innerHTML = html`<div class="head"><h1>${title}</h1></div><p>${words}</p>`;
        renderChanges();
        return;
    }

    const head = html`<div class="head"><h1>${file.name}</h1>
        ${file.draft && html`<button class="button" id="reset-file" data-action="reset">Reset all to defaults</button>
            <button class="button" id="copy-file" data-action="copy">Duplicate</button>`}
        <button class="button delete" id="delete-file" data-action="delete">Delete</button>
        ${file.draft && html`<div class="command"><code>${findCommand(file.name)}</code>
            <button class="link" id="copy-command" data-action="command">Copy</button></div>`}</div>`;
    if (!file.draft) {
        page.innerHTML = html`${head}<section class="card"><h2>This file cannot be used</h2>
            <p class="problem">${file.problem}</p></section>`;
        renderChanges();
        return;
    }

    const form = file.draft;

    // Test shapes are only for tests and trials, so they are a choice just for a file that already uses them.
    const offered = Object.entries(METHODS).filter(([method]) => method !== "fake" || file.form.method === "fake");
    const methods = offered.map(([method, {title, words, picture}]) => html`<button class="method"
        id="method-${method}" data-field="method" data-value="${method}" aria-pressed="${method === form.method}">
        <span class="picture"><svg viewBox="0 0 210 120" aria-hidden="true">${picture}</svg></span>
        <span class="words"><b>${title}</b><span>${words}</span></span>
        <span class="check"><svg class="icon" viewBox="0 0 19 19" aria-hidden="true"><path d="M4 10.5l4 4 8-9"/></svg></span></button>`);
    page.innerHTML = html`${head}<section><h2>Suggestion approach</h2><div class="methods">${methods}</div></section>
        <div>
        ${form.method === "image" && section("approach", METHODS.image.title, imageSettings(form))}
        ${form.method === "guide" && section("approach", METHODS.guide.title, guideSettings(form))}
        ${section("sketch", "Sketch", sketchSettings(form))}${section("drawing", "Drawing", drawingSettings(form))}
        ${listedSections(form)}${section("developers", "For developers", developerSettings(form))}</div>`;

    // Return to where the person was, then fill in what needs the server.
    placeArea(form.focus_area);
    attachCamera();
    find("#scroll").scrollTop = scrolled;
    if (focused) document.getElementById(focused)?.focus({preventScroll: true});
    checkFields();
}

function openFile(name) {
    stopCamera();
    Object.assign(state, {current: name, showErrors: false, errors: {}, isCustomPaper: false});
    render();
    find("#scroll").scrollTop = 0;
}

function changeField(name, value) {
    const form = currentFile().draft;

    // The model menu names the guide too, since each model belongs to one.
    if (name === "guide_model" && value.includes(":")) {
        form.guide = value.slice(0, value.indexOf(":"));
        value = value.slice(form.guide.length + 1);
    }
    if (name === "paper") {
        const paper = state.paper.sizes.find(({label}) => label === value);
        state.isCustomPaper = !paper;
        if (paper) Object.assign(form.listed, {[state.paper.widthKey]: paper.width, [state.paper.heightKey]: paper.height});
    } else if (name.includes(".")) {
        form.listed[name] = value;
    } else {
        form[name] = value;
    }
}

// Give a setting the value another form holds, such as the saved one or the defaults.
function copyField(name, source) {
    const {listed, guide} = structuredClone(source);
    const form = currentFile().draft;
    if (name === "paper") {
        for (const key of [state.paper.widthKey, state.paper.heightKey]) form.listed[key] = listed[key];
        state.isCustomPaper = false;
        return;
    }
    if (name === "guide_model") form.guide = guide;
    if (name.includes(".")) form.listed[name] = listed[name];
    else form[name] = structuredClone(source[name]);
}

// Give a section its defaults, again while that brings settings into view that differ, such as a folder for drawings.
function resetSection(name) {
    const listHere = () => listChosen(find(`[data-section="${CSS.escape(name)}"]`));
    for (let chosen = listHere(); chosen.length; chosen = listHere()) {
        chosen.forEach(setting => copyField(setting, state.defaults));
        render();
    }
}

// Read a control as the value it stands for. An unfinished number is nothing yet, which the server asks to fill in.
function readControl({type, checked, value, valueAsNumber, tagName, dataset}) {
    if (type === "checkbox") return checked;
    if (type === "number") return Number.isNaN(valueAsNumber) ? null : valueAsNumber;
    return tagName === "SELECT" && dataset.field.includes(".") ? JSON.parse(value) : value;
}
const isTyped = control => ["text", "textarea", "number"].includes(control.type);

// Ask in a dialog, and keep it open with the reason when the answer cannot be carried out.
function openDialog(content, confirm) {
    const dialog = find("#dialog");
    dialog.innerHTML = html`<form>${content}</form>`;
    dialog.showModal();
    dialog.querySelector("form").onsubmit = async event => {
        event.preventDefault();
        try {
            await confirm(event.target);
            dialog.close();
        } catch (error) {
            dialog.querySelector(".error").textContent = error.message;
        }
    };
}

// Ask for a name, then create a file with every setting at its default, or a copy of the source.
function openCreateDialog(source) {
    const isEdited = source && isChanged(state.files.get(source));
    const words = source ? `A copy of ${source}${isEdited ? " as last saved, without your unsaved changes" : ""}.`
        : "Every setting starts at its default.";
    openDialog(html`<h2 id="dialog-title">${source ? `Duplicate ${source}` : "New settings file"}</h2><p>${words}</p>
        <label for="new-name">Name</label><input type="text" id="new-name" name="file" autocomplete="off" placeholder="pilot">
        <div class="error" role="alert"></div>
        <div class="actions"><button type="button" class="button" data-action="close">Cancel</button>
        <button class="button primary">Create</button></div>`,
    async form => {
        const file = await ask("/api/create", {name: form.file.value.trim(), source});
        keepWrittenFile(file);
        openFile(file.name);
        showToast(`Created ${file.name}`);
    });
}

function openDeleteDialog() {
    const file = currentFile();
    const note = file.name === "study" && "The study guide uses this file.";
    openDialog(html`<h2 id="dialog-title">Delete ${file.name}?</h2>
        <p>This removes ${state.folder}/${file.name}.toml. ${note} Saved drawings stay.</p><div class="error" role="alert"></div>
        <div class="actions"><button type="button" class="button" data-action="close">Keep it</button>
        <button class="button danger">Delete</button></div>`,
    async () => {
        await ask("/api/delete", {name: file.name, version: file.version});
        state.files.delete(file.name);
        openFile(null);
        showToast(`Deleted ${file.name}`);
    });
}

async function saveFile() {
    const file = currentFile();
    state.showErrors = true;
    await checkFields();

    // Take the person to the first field that stops the save.
    const [wrong] = Object.keys(state.errors);
    if (wrong) {
        const field = document.getElementById(wrong);
        const folded = field?.closest("details");
        if (folded) folded.open = true;
        field?.focus();
        return;
    }
    const draft = structuredClone(file.draft);
    try {
        const saved = await ask("/api/save", {name: file.name, form: draft, version: file.version});

        // Keep anything typed while the file was being saved as a new change.
        keepWrittenFile(saved, isSame(file.draft, draft) ? saved.form : file.draft);
        state.showErrors = false;
        render();
        showToast(`Saved ${saved.name}`);
    } catch (error) {
        showToast(error.message);
    }
}

async function toggleCamera() {
    if (state.camera) {
        stopCamera();
    } else {
        try {
            state.camera = await navigator.mediaDevices.getUserMedia({video: true});
        } catch {
            showToast("The camera is not available. Close other pages that use it, then allow it here.");
            return;
        }
    }
    render();
}

const ACTIONS = {
    create: () => openCreateDialog(""),
    copy: () => openCreateDialog(state.current),
    delete: openDeleteDialog,
    close: () => find("#dialog").close(),
    save: saveFile,
    camera: toggleCamera,
    undo() {
        currentFile().draft = structuredClone(currentFile().form);
        Object.assign(state, {showErrors: false, isCustomPaper: false});
        loadState().catch(error => showToast(error.message));
    },
    reset() {
        currentFile().draft = structuredClone(state.defaults);
        state.isCustomPaper = false;
        render();
    },
    command() {
        navigator.clipboard.writeText(findCommand(state.current))
            .then(() => showToast("Copied"), () => showToast("Select the command to copy it"));
    },
};

function syncTheme() {
    const system = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    const active = document.documentElement.dataset.theme ?? system;
    for (const button of document.querySelectorAll("[data-theme-choice]")) {
        button.setAttribute("aria-pressed", button.dataset.themeChoice === active);
    }
}

function chooseTheme(theme) {
    applyTheme(theme);
    syncTheme();
    try {
        localStorage.setItem(THEME_KEY, theme);
    } catch {
        // Without storage, the choice lasts until the page closes.
    }
}

// Turn a pointer drag into an area of the picture, as fractions with four decimals.
const roundShare = share => Math.round(share * 1e4) / 1e4;
function findPointer(event) {
    const box = find("#focus_area").getBoundingClientRect();
    const clamp = share => Math.min(1, Math.max(0, share));
    return [clamp((event.clientX - box.left) / box.width), clamp((event.clientY - box.top) / box.height)];
}
function findDraggedArea(event) {
    const [x, y] = findPointer(event);
    const [startX, startY] = state.dragFrom;
    return [Math.min(x, startX), Math.min(y, startY), Math.abs(x - startX), Math.abs(y - startY)].map(roundShare);
}

// Move the area with the arrow keys, or resize it with Shift, always inside the picture.
function nudgeArea(event) {
    const [moveX, moveY] = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[event.key] ?? [0, 0];
    if (!moveX && !moveY) return;

    event.preventDefault();
    const form = currentFile().draft;
    const [x, y, width, height] = form.focus_area ?? [0.1, 0.1, 0.8, 0.8];
    const clamp = (share, low, high) => roundShare(Math.min(high, Math.max(low, share)));
    const [stepX, stepY] = [moveX * AREA_STEP, moveY * AREA_STEP];
    form.focus_area = event.shiftKey
        ? [x, y, clamp(width + stepX, MIN_AREA_SHARE, 1 - x), clamp(height + stepY, MIN_AREA_SHARE, 1 - y)]
        : [clamp(x + stepX, 0, 1 - width), clamp(y + stepY, 0, 1 - height), width, height];
    render();
}

function watchPage() {
    document.addEventListener("click", event => {
        const button = event.target.closest("button");
        if (!button) return;

        const {action, file, themeChoice, reset, defaults, field, value} = button.dataset;
        if (action) ACTIONS[action]();
        else if (file !== undefined) openFile(file);
        else if (themeChoice) chooseTheme(themeChoice);
        else if (reset) {
            copyField(reset, currentFile().form);
            render();
        } else if (defaults) {
            // The button sits in the section's title, which would otherwise fold.
            event.preventDefault();
            resetSection(defaults);
        } else if (field) {
            changeField(field, field.includes(".") ? JSON.parse(value) : value);
            render();
        }
    });

    // Text and numbers are read at each key press, and the other fields when they change.
    document.addEventListener("input", event => {
        if (!isTyped(event.target) || !event.target.dataset.field) return;
        changeField(event.target.dataset.field, readControl(event.target));
        renderChanges();
        clearTimeout(watchPage.timer);
        watchPage.timer = setTimeout(checkFields, CHECK_DELAY_MS);
    });
    document.addEventListener("change", event => {
        if (isTyped(event.target) || !event.target.dataset.field) return;
        changeField(event.target.dataset.field, readControl(event.target));
        render();
    });
    document.addEventListener("toggle", event => {
        const {section: name} = event.target.dataset ?? {};
        if (name) state.openSections[event.target.open ? "add" : "delete"](name);
    }, true);

    // Drag out the focus area. A slip that is too small leaves the area as it was.
    document.addEventListener("pointerdown", event => {
        if (!event.target.closest("#focus_area")) return;
        state.dragFrom = findPointer(event);
        event.preventDefault();
        find("#focus_area").focus({preventScroll: true});
    });
    document.addEventListener("pointermove", event => state.dragFrom && placeArea(findDraggedArea(event)));
    document.addEventListener("pointerup", event => {
        if (!state.dragFrom) return;
        const area = findDraggedArea(event);
        state.dragFrom = null;
        if (area[2] >= MIN_AREA_SHARE && area[3] >= MIN_AREA_SHARE) currentFile().draft.focus_area = area;
        render();
    });
    document.addEventListener("pointercancel", () => {
        state.dragFrom = null;
        placeArea(currentFile()?.draft?.focus_area);
    });
    document.addEventListener("keydown", event => event.target.id === "focus_area" && nudgeArea(event));

    // Pick up files changed elsewhere when the person comes back, but never while they answer a dialog.
    window.addEventListener("focus", () => find("#dialog").open || loadState(true).catch(error => showToast(error.message)));
    window.addEventListener("beforeunload", event => {
        if ([...state.files.values()].some(file => file.draft && isChanged(file))) event.preventDefault();
    });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", syncTheme);
}

document.addEventListener("DOMContentLoaded", () => {
    syncTheme();
    watchPage();
    watchTips();
    loadState().catch(error => showToast(error.message));
});
